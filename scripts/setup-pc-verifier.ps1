#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Sets up the PC verifier (KAN-379): the PR verifier runs on this PC under its own Windows user.

.DESCRIPTION
  Why: the verifier GitHub App's key cannot be used from the cloud, so the verifier runs here. It runs as a separate
  standard Windows user (default "operon-verifier") that alone can read the app's .pem and a read-only GitHub token.
  The coding agent runs as you and must not be able to read the key or change what the verifier runs.
  Task Scheduler starts scripts\run_pc_verifier.py as that user every few minutes (default 30).

  Run each step from an elevated Windows PowerShell 5.1, in this order:
    1. -Step Account     create the Windows user
    2. (by hand)         sign in once as that user and install and sign in to Claude Code (the Account step says how)
    3. -Step Install     copy the runner, store the secrets, lock the folders, register the scheduled task
    4. -Step Check       show the task state, the newest log and who can read the secrets
    -Step Uninstall      remove the task and the secrets (the account stays)

  No secret is ever printed or written to the repo. Passwords and the token are asked for as secure strings.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup-pc-verifier.ps1 -Step Account
  powershell -ExecutionPolicy Bypass -File scripts\setup-pc-verifier.ps1 -Step Install -PemPath "$env:USERPROFILE\Downloads\operon-verifier.private-key.pem"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Account', 'Install', 'Check', 'Uninstall')]
    [string]$Step,
    [string]$UserName = 'operon-verifier',
    [string]$PemPath = '',
    [string]$AppId = '5966259',
    [int]$IntervalMinutes = 30
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$TaskName = 'Operon PC verifier'
$UserProfile = Join-Path 'C:\Users' $UserName
$Home2 = Join-Path $UserProfile '.operon-verifier'     # everything of the verifier lives here
$SecretsDir = Join-Path $Home2 'secrets'
$StateDir = Join-Path $Home2 'state'
$BinDir = Join-Path $Home2 'bin'
$ConfigPath = Join-Path $Home2 'config.json'

# Principals other than the verifier that must not be able to change a program folder or the verifier's files.
# Vickey's own account is added at run time (it is whoever runs this script, even if elevated).
$UnsafeNames = @('Users', 'Authenticated Users', 'Everyone', 'INTERACTIVE')
# Real write bits only (Modify and FullControl also carry the read bits, so using them would flag a read-only entry such as
# Users: ReadAndExecute): WriteData 0x2, AppendData 0x4, WriteExtendedAttributes 0x10, DeleteSubdirectoriesAndFiles 0x40,
# WriteAttributes 0x100, Delete 0x10000, ChangePermissions 0x40000, TakeOwnership 0x80000, plus the generic bits
# GENERIC_WRITE 0x40000000 and GENERIC_ALL 0x10000000, which show up as raw numbers on inherit-only entries.
$WriteMask = [int64]0x500D0156

function Resolve-Sid([string]$Name) {
    return (New-Object System.Security.Principal.NTAccount($Name)).Translate([System.Security.Principal.SecurityIdentifier])
}

function Get-VerifierSid {
    return Resolve-Sid "$env:COMPUTERNAME\$UserName"
}

function Assert-Folder([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { throw "$What not found: $Path" }
}

# A program folder is only trusted if Vickey's account cannot change it: otherwise the coding agent (who runs as her)
# could swap git, Python or Claude Code for its own and read the key through them.
function Assert-NotWritableByOthers([string]$Path) {
    $mySid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    $verifierSid = Get-VerifierSid
    $bad = @()
    foreach ($ace in (Get-Acl -LiteralPath $Path).Access) {
        if ($ace.AccessControlType -ne 'Allow') { continue }
        if (([int64]$ace.FileSystemRights -band $WriteMask) -eq 0) { continue }
        try { $sid = $ace.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]) } catch { continue }
        if ($sid -eq $verifierSid) { continue }
        $short = ($ace.IdentityReference.Value -split '\\')[-1]
        if ($sid -eq $mySid -or $UnsafeNames -contains $short) {
            $bad += "$($ace.IdentityReference.Value) ($($ace.FileSystemRights))"
        }
    }
    if (@($bad).Count -gt 0) {
        throw ("Not safe: $Path can be changed by " + ($bad -join ', ') +
            ". Install the program for all users with an installer run as administrator, so only Administrators can write there.")
    }
}

function Find-MachinePython {
    $found = @(Get-ChildItem 'C:\Program Files' -Directory -Filter 'Python3*' -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'python.exe') } |
        Sort-Object Name -Descending)
    foreach ($dir in $found) {
        $exe = Join-Path $dir.FullName 'python.exe'
        if ($dir.Name -match '^Python3(\d+)' -and [int]$Matches[1] -ge 12) { return $exe }
    }
    throw 'No machine-wide Python 3.12 or newer under C:\Program Files\Python3*. Install it "for all users" (not a per-user or venv Python).'
}

# Run icacls and stop with a plain message if it fails.
function Invoke-Icacls([string]$Path, [string[]]$IcaclsArgs, [string]$What) {
    & icacls.exe $Path @IcaclsArgs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls failed ($What) on $Path (exit $LASTEXITCODE)." }
}

# Set an ACL from scratch with icacls only: reset to the defaults, stop inheriting (dropping the inherited entries), grant
# FullControl to the listed accounts and nobody else, then make $Owner the owner. A folder grants (OI)(CI) so its files
# follow; $Recurse applies everything to what is inside too. The owner goes LAST: afterwards, for the secrets folder,
# administrators lose access. Returns the accounts that were granted, so the caller can check them without reading back.
function Set-LockedAcl([string]$Path, [string[]]$Accounts, [string]$Owner, [switch]$Recurse) {
    $isFolder = Test-Path -LiteralPath $Path -PathType Container
    $suffix = ''
    if ($isFolder) { $suffix = ':(OI)(CI)F' } else { $suffix = ':F' }
    $tree = @()
    if ($Recurse) { $tree = @('/T') }
    Invoke-Icacls $Path (@('/reset') + $tree) 'reset'
    Invoke-Icacls $Path (@('/inheritance:r') + $tree) 'stop inheriting'
    $grants = @()
    foreach ($account in $Accounts) { $grants += ('{0}{1}' -f $account, $suffix) }
    Invoke-Icacls $Path (@('/grant:r') + $grants + $tree) 'grant'
    Invoke-Icacls $Path (@('/setowner', $Owner) + $tree) 'set owner'
    return @($Accounts)
}

function Show-Acl([string]$Path) {
    $lines = @(& icacls.exe $Path 2>$null)
    if ($LASTEXITCODE -ne 0) {
        Write-Host '  (not readable from this window: only the verifier user has access, as intended)'
        return
    }
    foreach ($line in $lines) { if ("$line".Trim()) { Write-Host "  $line" } }
}

# The current user's own account must not be among the accounts that were granted.
function Assert-NoCurrentUser([string]$Path, [string[]]$Accounts) {
    $mySid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    foreach ($account in $Accounts) {
        try { $sid = Resolve-Sid $account } catch { continue }
        if ($sid -eq $mySid) { throw "The ACL of $Path lists your own account. Stopping." }
    }
}

# Read an ACL back with icacls (only for folders still open to administrators) and check it holds exactly the expected accounts.
function Assert-IcaclsHolds([string]$Path, [string[]]$Accounts) {
    $text = (@(& icacls.exe $Path) -join "`n")
    if ($LASTEXITCODE -ne 0) { throw "Could not read the ACL of $Path back." }
    $me = [regex]::Escape($env:USERNAME)
    if ($text -match "(?im)\\${me}[:\s]") { throw "The ACL of $Path still lists your account. Stopping." }
    foreach ($bad in @('Everyone', 'Authenticated Users', 'BUILTIN\Users')) {
        if ($text.Contains($bad)) { throw "The ACL of $Path still lists $bad. Stopping." }
    }
    foreach ($account in $Accounts) {
        $short = ($account -split '\\')[-1]
        if (-not $text.Contains($short)) { throw "The ACL of $Path does not list $account. Stopping." }
    }
}

# On a re-run (or Uninstall) the locked secrets folder is closed to administrators too: take it over for this run.
# Install locks it again at the end.
function Open-SecretsForAdmin {
    if (-not (Test-Path -LiteralPath $SecretsDir)) { return }
    & takeown.exe /F $SecretsDir /R /D Y | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "takeown failed on $SecretsDir (exit $LASTEXITCODE)." }
    & icacls.exe $SecretsDir /grant 'BUILTIN\Administrators:(OI)(CI)F' /T | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "icacls could not give Administrators access to $SecretsDir (exit $LASTEXITCODE)." }
}

function Read-SecureText([string]$Prompt) {
    $secure = Read-Host -Prompt $Prompt -AsSecureString
    $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

function Write-Utf8NoBom([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

# ---------------------------------------------------------------------------------------------------------------
function Step-Account {
    $existing = Get-LocalUser -Name $UserName -ErrorAction SilentlyContinue
    if (-not $existing) {
        Write-Host "Creating the local user '$UserName'. Choose a long password; you will need it once more for the task."
        $pw = Read-Host -Prompt "Password for $UserName" -AsSecureString
        New-LocalUser -Name $UserName -Password $pw -PasswordNeverExpires -UserMayNotChangePassword `
            -AccountNeverExpires -Description 'Runs the Operon PR verifier (KAN-379)' | Out-Null
        Write-Host "Created '$UserName'."
    } else {
        Write-Host "'$UserName' already exists."
    }
    # A standard user only: never in Administrators.
    $admins = Get-LocalGroupMember -Group 'Administrators' -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "*\$UserName" }
    if ($admins) {
        Remove-LocalGroupMember -Group 'Administrators' -Member $UserName
        Write-Host "Removed '$UserName' from Administrators."
    }
    Write-Host ''
    Write-Host 'Next, by hand (Windows makes the profile folder only at the first sign-in):'
    Write-Host "  1. runas /user:$UserName powershell"
    Write-Host '  2. in that window:  irm https://claude.ai/install.ps1 | iex'
    Write-Host '  3. then run:  claude    and sign in with your Claude subscription. Then exit the window.'
    Write-Host "  4. back here:  -Step Install -PemPath <the app's .pem file>"
}

function Step-Install {
    Assert-Folder $UserProfile "The profile of '$UserName' (sign in once as that user, see -Step Account)"
    if (-not $PemPath -or -not (Test-Path -LiteralPath $PemPath -PathType Leaf)) { throw 'Give -PemPath: the app private key (.pem) you downloaded from GitHub.' }
    if ($AppId -notmatch '^\d{1,12}$') { throw '-AppId must be digits.' }
    if ($IntervalMinutes -lt 5) { throw '-IntervalMinutes must be 5 or more.' }

    # The programs the verifier runs must be installed where only Administrators can change them.
    $gitDir = 'C:\Program Files\Git'
    $gitExe = Join-Path $gitDir 'cmd\git.exe'
    if (-not (Test-Path $gitExe)) { $gitExe = Join-Path $gitDir 'bin\git.exe' }
    $opensslDir = Join-Path $gitDir 'usr\bin'
    if (-not (Test-Path $gitExe)) { throw 'Git for Windows is not under C:\Program Files\Git.' }
    if (-not (Test-Path (Join-Path $opensslDir 'openssl.exe'))) { throw "No openssl.exe in $opensslDir (it comes with Git for Windows)." }
    $gitBash = Join-Path $gitDir 'bin\bash.exe'
    $python = Find-MachinePython
    $claude = Join-Path $UserProfile '.local\bin\claude.exe'
    if (-not (Test-Path $claude)) { throw "Claude Code is not installed for '$UserName': $claude is missing (see -Step Account, step 2)." }

    Assert-NotWritableByOthers $gitDir
    $pyDir = Split-Path $python -Parent
    Assert-NotWritableByOthers $pyDir
    foreach ($sub in @('Lib\site-packages', 'Scripts')) {
        $subPath = Join-Path $pyDir $sub
        if (Test-Path -LiteralPath $subPath) { Assert-NotWritableByOthers $subPath }   # a writable site-packages would let a module be planted
    }
    # claude.exe lives in the verifier's own profile, which only that user and admins can change: checked after the ACLs below.

    $runner = Join-Path $PSScriptRoot 'run_pc_verifier.py'
    if (-not (Test-Path $runner)) { throw "run_pc_verifier.py is not next to this script: $runner" }

    foreach ($dir in @($Home2, $SecretsDir, $StateDir, $BinDir)) {
        if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    }

    # Fill the folder first (we are elevated, so we can write), then lock it.
    Open-SecretsForAdmin
    $token = Read-SecureText 'Read-only GitHub token (fine-grained, public repos only)'
    if (-not $token) { throw 'The token is empty.' }
    Copy-Item -LiteralPath $PemPath -Destination (Join-Path $SecretsDir 'operon-verifier.pem') -Force
    Write-Utf8NoBom (Join-Path $SecretsDir 'gh-token.txt') $token
    $token = $null
    Copy-Item -LiteralPath $runner -Destination (Join-Path $BinDir 'run_pc_verifier.py') -Force

    $config = [ordered]@{
        repo             = 'vickey-kapoor/Operon'
        app_id           = $AppId
        key_file         = (Join-Path $SecretsDir 'operon-verifier.pem')
        gh_token_file    = (Join-Path $SecretsDir 'gh-token.txt')
        clone_dir        = (Join-Path $StateDir 'main-clone')
        state_dir        = $StateDir
        claude_exe       = $claude
        git_exe          = $gitExe
        python_exe       = $python
        openssl_dir      = $opensslDir
        secrets_dir      = $SecretsDir
        min_free_mb      = 1500
        claude_timeout_s = 1800
        verifier_model   = 'opus'
        top_review_model = 'fable'
    }
    if (Test-Path $gitBash) { $config['git_bash'] = $gitBash }
    Write-Utf8NoBom $ConfigPath ($config | ConvertTo-Json)

    # ACLs. The verifier owns the secrets folder and nobody else, not even Administrators or SYSTEM, can read it by
    # default. (An elevated administrator can still take ownership and grant themselves access: Windows allows that.
    # The aim is to keep the coding agent, which runs as you without elevation, out.)
    $verifier = "$env:COMPUTERNAME\$UserName"
    $shared = @($verifier, 'NT AUTHORITY\SYSTEM', 'BUILTIN\Administrators')
    [void](Set-LockedAcl $Home2 $shared $verifier)                       # the folder itself; its children are locked next
    [void](Set-LockedAcl $BinDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $StateDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $ConfigPath $shared $verifier)
    Assert-IcaclsHolds $Home2 $shared
    Assert-IcaclsHolds $BinDir $shared
    Assert-IcaclsHolds $StateDir $shared
    Assert-IcaclsHolds $ConfigPath $shared
    # The secrets folder last of all: once the owner is the verifier, administrators can no longer read it.
    $secretsGranted = Set-LockedAcl $SecretsDir @($verifier) $verifier -Recurse
    Assert-NoCurrentUser $SecretsDir $secretsGranted
    Assert-NotWritableByOthers (Split-Path $claude -Parent)
    Write-Host 'Secrets folder ACL now:'
    Write-Host "  $verifier  FullControl (and nobody else)"

    # The scheduled task: every IntervalMinutes, as the verifier, never as Vickey.
    $cred = Get-Credential -UserName $verifier -Message "Windows password of $UserName (for the scheduled task)"
    $action = New-ScheduledTaskAction -Execute $python `
        -Argument ('-I "{0}" --config "{1}"' -f (Join-Path $BinDir 'run_pc_verifier.py'), $ConfigPath) `
        -WorkingDirectory $StateDir
    $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) `
        -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
        -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    # -User with -Password means "run whether the user is logged on or not" (LogonType Password); -Principal cannot be
    # combined with -Password, so the run level is given here.
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -User $verifier -Password $cred.GetNetworkCredential().Password -RunLevel Limited -Force | Out-Null
    Write-Host "Registered the scheduled task '$TaskName' (every $IntervalMinutes minutes, as $UserName)."
    Write-Host ''
    Write-Host "Now delete your own copy of the key: $PemPath (and empty the Recycle Bin)."
    Write-Host 'Then run -Step Check.'
}

function Step-Check {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $task) { Write-Host "No scheduled task '$TaskName'. Run -Step Install."; return }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host "Task state:     $($task.State)"
    Write-Host "Last run time:  $($info.LastRunTime)"
    Write-Host "Last result:    $($info.LastTaskResult)   (0 = the pass ran to the end)"
    Write-Host "Next run time:  $($info.NextRunTime)"
    $logs = Join-Path $StateDir 'logs'
    $newest = $null
    if (Test-Path $logs) { $newest = Get-ChildItem $logs -Filter '*.log' | Sort-Object Name | Select-Object -Last 1 }
    if ($newest) {
        Write-Host ''
        Write-Host "Newest log: $($newest.FullName)"
        Get-Content -LiteralPath $newest.FullName -Tail 30
    } else {
        Write-Host 'No log yet.'
    }
    Write-Host ''
    Write-Host "Who can use $SecretsDir :"
    if (Test-Path $SecretsDir) { Show-Acl $SecretsDir }
}

function Step-Uninstall {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed the scheduled task '$TaskName'."
    }
    if (Test-Path $SecretsDir) {
        # Admin may not have access (that is the point of the ACL), so take ownership first, then delete.
        Open-SecretsForAdmin
        Get-ChildItem -LiteralPath $SecretsDir -Force | Remove-Item -Recurse -Force
        Write-Host 'Deleted the contents of the secrets folder.'
    }
    Write-Host "The Windows user '$UserName' was left in place. To remove it and its files:"
    Write-Host "  Remove-LocalUser -Name $UserName"
    Write-Host "  (then delete $UserProfile)"
    Write-Host 'Also revoke the GitHub token, and remove the app key from GitHub if the key may have been seen.'
}

switch ($Step) {
    'Account'   { Step-Account }
    'Install'   { Step-Install }
    'Check'     { Step-Check }
    'Uninstall' { Step-Uninstall }
}
