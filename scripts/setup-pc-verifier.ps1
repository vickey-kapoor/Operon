#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Sets up the PC verifier (KAN-379): the PR verifier runs on this PC under its own Windows user.

.DESCRIPTION
  Why: the verifier GitHub App's key cannot be used from the cloud, so the verifier runs here. It runs as a separate
  standard Windows user (default "operon-verifier") that alone can read the app's .pem and a read-only GitHub token.
  The coding agent runs as you and must not be able to read the key or change what the verifier runs.
  Task Scheduler starts run_pc_verifier.py as that user every few minutes (default 30).

  Do NOT run this script from your own checkout of the repo: the coding agent runs as you and can edit that folder.
  Download it from GitHub main into a fresh folder and run it from there:
    $d = Join-Path $env:TEMP 'operon-setup'; New-Item -ItemType Directory -Force $d | Out-Null
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/vickey-kapoor/Operon/main/scripts/setup-pc-verifier.ps1 -OutFile "$d\setup-pc-verifier.ps1"
  The Install step then downloads the runner itself from GitHub main, never from a local folder, and prints its SHA256.
  It refuses to install when Windows would let a program on your account become administrator without a prompt
  (UAC off, or "elevate without prompting"), because then the coding agent could reach the key.

  Run each step from an elevated Windows PowerShell 5.1, in this order:
    1. -Step Account     create the Windows user
    2. (by hand)         sign in once as that user and install and sign in to Claude Code (the Account step says how)
    3. -Step Install     download the runner, store the secrets, lock the folders, register the scheduled task
    4. -Step Check       show the task state, the newest log and who can read the secrets
    -Step Uninstall      remove the task and the secrets (the account stays)

  No secret is ever printed or written to the repo. Passwords and the token are asked for as secure strings.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File "$env:TEMP\operon-setup\setup-pc-verifier.ps1" -Step Account
  powershell -ExecutionPolicy Bypass -File "$env:TEMP\operon-setup\setup-pc-verifier.ps1" -Step Install -PemPath "$env:USERPROFILE\Downloads\operon-verifier.private-key.pem"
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
$RunnerUrl = 'https://raw.githubusercontent.com/vickey-kapoor/Operon/main/scripts/run_pc_verifier.py'
# Well-known SIDs, so nothing depends on the language of Windows.
$SidAdministrators = 'S-1-5-32-544'
$SidSystem = 'S-1-5-18'

# The only accounts that may hold a write bit on a program the verifier runs (compared by SID, not by name):
# Administrators, SYSTEM, TrustedInstaller and CREATOR OWNER (a placeholder that only applies to new files).
$AllowedWriterSids = @($SidAdministrators, $SidSystem, 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464', 'S-1-3-0')
# Accounts that must never appear on the verifier's own folders: Everyone, Authenticated Users, Users.
$ForbiddenSids = @('S-1-1-0', 'S-1-5-11', 'S-1-5-32-545')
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

# A program is only trusted if nobody but the allowed writers can change it: otherwise the coding agent (who runs as
# you) could swap git, openssl, Python or Claude Code for its own and read the key through them. Works on a file or a
# folder. -AllowVerifier is for claude.exe, which lives in the verifier's own profile.
function Assert-NotWritableByOthers([string]$Path, [switch]$AllowVerifier) {
    $verifierSid = (Get-VerifierSid).Value
    $bad = @()
    foreach ($ace in (Get-Acl -LiteralPath $Path).Access) {
        if ($ace.AccessControlType -ne 'Allow') { continue }
        if (([int64]$ace.FileSystemRights -band $WriteMask) -eq 0) { continue }
        try { $sid = $ace.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value }
        catch { $bad += "$($ace.IdentityReference.Value) (unknown account)"; continue }
        if ($AllowedWriterSids -contains $sid) { continue }
        if ($AllowVerifier -and $sid -eq $verifierSid) { continue }
        $bad += "$($ace.IdentityReference.Value) ($($ace.FileSystemRights))"
    }
    if (@($bad).Count -gt 0) {
        throw ("Not safe: $Path can be changed by " + ($bad -join ', ') +
            ". Install the program for all users with an installer run as administrator, so only Administrators can write there.")
    }
}

# UAC must be on and must ask before a program on your account becomes administrator. If it does not ask, the coding
# agent (which runs as you) could start an elevated process silently and read the verifier's key.
function Assert-UacAsks {
    $key = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'
    $lua = $null
    $prompt = 5
    try { $lua = (Get-ItemProperty -Path $key -Name EnableLUA -ErrorAction Stop).EnableLUA } catch { $lua = $null }
    try { $prompt = (Get-ItemProperty -Path $key -Name ConsentPromptBehaviorAdmin -ErrorAction Stop).ConsentPromptBehaviorAdmin } catch { $prompt = 5 }
    if ($lua -ne 1) { throw 'User Account Control is off (EnableLUA is not 1). Turn it on and restart, or the coding agent could become administrator silently and read the key.' }
    if ($prompt -eq 0) { throw 'UAC is set to elevate without prompting (ConsentPromptBehaviorAdmin = 0). Set it to ask for consent, or the coding agent could become administrator silently and read the key.' }
}

# Check a program file and the folder it sits in.
function Assert-ProgramSafe([string]$File, [switch]$AllowVerifier) {
    if ($AllowVerifier) {
        Assert-NotWritableByOthers $File -AllowVerifier
        Assert-NotWritableByOthers (Split-Path $File -Parent) -AllowVerifier
    } else {
        Assert-NotWritableByOthers $File
        Assert-NotWritableByOthers (Split-Path $File -Parent)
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

# Lock ONE file or folder with icacls only. The order matters: reset to the defaults, GRANT the wanted accounts first,
# only then remove the inherited entries (so the administrator running this still has access until the grant is in),
# and set the owner LAST. A folder grants (OI)(CI) so what is inside follows. $Accounts may be names or '*S-1-5-...' SIDs.
# -Recurse does the same for everything inside (only for folders that keep Administrators in, so access is never lost).
function Set-LockedAcl([string]$Path, [string[]]$Accounts, [string]$Owner, [switch]$Recurse) {
    $suffix = ':F'
    if (Test-Path -LiteralPath $Path -PathType Container) { $suffix = ':(OI)(CI)F' }
    $tree = @()
    if ($Recurse) { $tree = @('/T') }
    $grants = @()
    foreach ($account in $Accounts) { $grants += ('{0}{1}' -f $account, $suffix) }
    Invoke-Icacls $Path (@('/reset') + $tree) 'reset'
    Invoke-Icacls $Path (@('/grant:r') + $grants + $tree) 'grant'
    Invoke-Icacls $Path (@('/inheritance:r') + $tree) 'stop inheriting'
    Invoke-Icacls $Path (@('/setowner', $Owner) + $tree) 'set owner'
    return @($Accounts)
}

# The secrets folder: each file first, then the folder itself, last of all. Once the folder's inheritance is removed and
# its owner is the verifier, administrators lose access, so nothing may touch it after this (no /T on the folder).
function Lock-SecretsFolder([string]$Verifier) {
    $files = @(Get-ChildItem -LiteralPath $SecretsDir -Force -Recurse | Sort-Object { $_.FullName.Length } -Descending)
    foreach ($item in $files) { [void](Set-LockedAcl $item.FullName @($Verifier) $Verifier) }
    return (Set-LockedAcl $SecretsDir @($Verifier) $Verifier)
}

function Show-Acl([string]$Path) {
    $lines = @(& icacls.exe $Path 2>$null)
    if ($LASTEXITCODE -ne 0) {
        Write-Host '  (not readable from this window: only the verifier user has access, as intended)'
        return
    }
    foreach ($line in $lines) { if ("$line".Trim()) { Write-Host "  $line" } }
}

# Turn a name or a '*S-1-...' SID text into a SecurityIdentifier.
function Resolve-Account([string]$Account) {
    if ($Account.StartsWith('*')) { return (New-Object System.Security.Principal.SecurityIdentifier($Account.Substring(1))) }
    return (Resolve-Sid $Account)
}

# The current user's own account must not be among the accounts that were granted.
function Assert-NoCurrentUser([string]$Path, [string[]]$Accounts) {
    $mySid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    foreach ($account in $Accounts) {
        $sid = Resolve-Account $account
        if ($sid -eq $mySid) { throw "The ACL of $Path lists your own account. Stopping." }
    }
}

# Read an ACL back (only for items still open to administrators) and check it holds exactly the expected accounts.
function Assert-AclHolds([string]$Path, [string[]]$Accounts) {
    $mySid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User
    $expected = @($Accounts | ForEach-Object { (Resolve-Account $_).Value } | Sort-Object -Unique)
    $found = @()
    foreach ($ace in (Get-Acl -LiteralPath $Path).Access) {
        $sid = $ace.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier])
        if ($sid -eq $mySid) { throw "The ACL of $Path still lists your account. Stopping." }
        if ($ForbiddenSids -contains $sid.Value) { throw "The ACL of $Path still lists $($ace.IdentityReference.Value). Stopping." }
        $found += $sid.Value
    }
    $found = @($found | Sort-Object -Unique)
    if (($found -join ',') -ne ($expected -join ',')) {
        throw "The ACL of $Path is not what was granted (found: $($found -join ', ')). Stopping."
    }
}

# On a re-run (or Uninstall) the locked secrets folder is closed to administrators too: take it over for this run.
# Install locks it again at the end.
function Open-SecretsForAdmin {
    if (-not (Test-Path -LiteralPath $SecretsDir)) { return }
    & takeown.exe /F $SecretsDir /R /D Y | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "takeown failed on $SecretsDir (exit $LASTEXITCODE)." }
    & icacls.exe $SecretsDir /grant "*${SidAdministrators}:(OI)(CI)F" /T | Out-Null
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
    $admins = Get-LocalGroupMember -SID $SidAdministrators -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "*\$UserName" }
    if ($admins) {
        Remove-LocalGroupMember -SID $SidAdministrators -Member $UserName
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

    Assert-UacAsks

    # The programs the verifier runs must be installed where only Administrators can change them.
    $gitDir = 'C:\Program Files\Git'
    $gitExe = Join-Path $gitDir 'cmd\git.exe'
    if (-not (Test-Path $gitExe)) { $gitExe = Join-Path $gitDir 'bin\git.exe' }
    $opensslDir = Join-Path $gitDir 'usr\bin'
    $opensslExe = Join-Path $opensslDir 'openssl.exe'
    if (-not (Test-Path $gitExe)) { throw 'Git for Windows is not under C:\Program Files\Git.' }
    if (-not (Test-Path $opensslExe)) { throw "No openssl.exe in $opensslDir (it comes with Git for Windows)." }
    $gitBash = Join-Path $gitDir 'bin\bash.exe'
    $python = Find-MachinePython
    $claude = Join-Path $UserProfile '.local\bin\claude.exe'
    if (-not (Test-Path $claude)) { throw "Claude Code is not installed for '$UserName': $claude is missing (see -Step Account, step 2)." }

    Assert-NotWritableByOthers $gitDir
    Assert-ProgramSafe $gitExe
    Assert-ProgramSafe $opensslExe
    $pyDir = Split-Path $python -Parent
    Assert-ProgramSafe $python
    foreach ($sub in @('Lib\site-packages', 'Scripts')) {
        $subPath = Join-Path $pyDir $sub
        if (Test-Path -LiteralPath $subPath) { Assert-NotWritableByOthers $subPath }   # a writable site-packages would let a module be planted
    }
    # claude.exe lives in the verifier's own profile, so the verifier itself may write there (nobody else may).
    Assert-ProgramSafe $claude -AllowVerifier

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
    # The runner comes from GitHub main, never from a local folder (your checkout can be edited by the coding agent).
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $runnerPath = Join-Path $BinDir 'run_pc_verifier.py'
    Invoke-WebRequest -UseBasicParsing -Uri $RunnerUrl -OutFile $runnerPath
    if (-not (Test-Path $runnerPath) -or (Get-Item $runnerPath).Length -lt 2000) { throw "The runner download from $RunnerUrl failed or is too small." }
    Write-Host "Runner SHA256: $((Get-FileHash -Algorithm SHA256 -LiteralPath $runnerPath).Hash)  (from $RunnerUrl)"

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
        pass_budget_s    = 6000
        verifier_model   = 'opus'
        top_review_model = 'fable'
    }
    if (Test-Path $gitBash) { $config['git_bash'] = $gitBash }
    Write-Utf8NoBom $ConfigPath ($config | ConvertTo-Json)

    # ACLs. The verifier owns the secrets folder and nobody else, not even Administrators or SYSTEM, can read it by
    # default. (An elevated administrator can still take ownership and grant themselves access: Windows allows that.
    # The aim is to keep the coding agent, which runs as you without elevation, out.)
    $verifier = "$env:COMPUTERNAME\$UserName"
    $shared = @($verifier, "*$SidSystem", "*$SidAdministrators")
    [void](Set-LockedAcl $Home2 $shared $verifier)                       # the folder itself; its children are locked next
    [void](Set-LockedAcl $BinDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $StateDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $ConfigPath $shared $verifier)
    foreach ($locked in @($Home2, $BinDir, $StateDir, $ConfigPath)) { Assert-AclHolds $locked $shared }
    # The secrets folder last of all (its files first): afterwards administrators can no longer read it.
    $secretsGranted = Lock-SecretsFolder $verifier
    Assert-NoCurrentUser $SecretsDir $secretsGranted
    Write-Host 'Secrets folder ACL now:'
    Write-Host "  $verifier  FullControl (and nobody else)"

    # The scheduled task: every IntervalMinutes, as the verifier, never as Vickey.
    $cred = Get-Credential -UserName $verifier -Message "Windows password of $UserName (for the scheduled task)"
    $action = New-ScheduledTaskAction -Execute $python `
        -Argument ('-I "{0}" --config "{1}"' -f (Join-Path $BinDir 'run_pc_verifier.py'), $ConfigPath) `
        -WorkingDirectory $StateDir
    $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) `
        -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes)
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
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
