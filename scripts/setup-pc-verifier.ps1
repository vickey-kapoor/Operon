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

  Close VS Code and Claude Code (the coding agent) before step 1 and keep them closed until step 3 has finished.
  Install refuses unsafe setups (writable programs, writable PATH folders, hooks in the verifier's Claude settings).
  Install deletes your copy of the .pem after the copy is verified (-KeepPem keeps it).
  -RequireAlwaysNotify makes Install refuse unless UAC is on "Always notify" (see docs/verifier-app.md).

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
    [int]$IntervalMinutes = 30,
    [switch]$RequireAlwaysNotify,
    [switch]$KeepPem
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
# Well-known SIDs, so group names do not depend on the language of Windows (takeown's /D Y still assumes English Windows).
$SidAdministrators = 'S-1-5-32-544'
$SidSystem = 'S-1-5-18'
$SidUsers = 'S-1-5-32-545'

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
function Get-UnsafeWriters($Acl, [switch]$AllowVerifier) {
    $verifierSid = (Get-VerifierSid).Value
    $bad = @()
    # The owner can always change the permissions, so the owner must be an allowed writer too.
    try { $ownerSid = ([System.Security.Principal.NTAccount]$Acl.Owner).Translate([System.Security.Principal.SecurityIdentifier]).Value }
    catch { $ownerSid = $null }
    if (-not $ownerSid) { $bad += "$($Acl.Owner) (owner, unknown account)" }
    elseif (-not (($AllowedWriterSids -contains $ownerSid) -or ($AllowVerifier -and $ownerSid -eq $verifierSid))) {
        $bad += "$($Acl.Owner) (owner)"
    }
    foreach ($ace in $Acl.Access) {
        if ($ace.AccessControlType -ne 'Allow') { continue }
        if (([int64]$ace.FileSystemRights -band $WriteMask) -eq 0) { continue }
        try { $sid = $ace.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value }
        catch { $bad += "$($ace.IdentityReference.Value) (unknown account)"; continue }
        if ($AllowedWriterSids -contains $sid) { continue }
        if ($AllowVerifier -and $sid -eq $verifierSid) { continue }
        $bad += "$($ace.IdentityReference.Value) ($($ace.FileSystemRights))"
    }
    return @($bad)
}

function Assert-NotWritableByOthers([string]$Path, [switch]$AllowVerifier) {
    $bad = @(Get-UnsafeWriters (Get-Acl -LiteralPath $Path) -AllowVerifier:$AllowVerifier)
    if (@($bad).Count -gt 0) {
        throw ("Not safe: $Path can be changed by " + ($bad -join ', ') +
            ". Install the program for all users with an installer run as administrator, so only Administrators can write there.")
    }
}

# The same check for every file and folder under a root (a planted file deep inside Git or Python would run too).
# Items with the same ACL (same SDDL) are judged once.
function Assert-TreeNotWritableByOthers([string]$Root, [switch]$AllowVerifier) {
    $errs = @()
    $items = @(Get-ChildItem -LiteralPath $Root -Recurse -Force -ErrorVariable +errs -ErrorAction SilentlyContinue)
    if (@($errs).Count -gt 0) { throw "Could not read everything under $Root ($(@($errs).Count) errors, first: $($errs[0])). Run this from an elevated window." }
    $cache = @{}
    $all = @((Get-Item -LiteralPath $Root -Force)) + $items
    foreach ($item in $all) {
        $acl = Get-Acl -LiteralPath $item.FullName
        $key = $acl.Sddl
        if (-not $cache.ContainsKey($key)) { $cache[$key] = @(Get-UnsafeWriters $acl -AllowVerifier:$AllowVerifier) }
        if (@($cache[$key]).Count -gt 0) {
            throw ("Not safe: $($item.FullName) can be changed by " + ($cache[$key] -join ', ') +
                ". Install the program for all users with an installer run as administrator, so only Administrators can write there.")
        }
    }
    Write-Host "Checked $(@($all).Count) items under $Root ($(@($cache.Keys).Count) different permission sets): only Administrators can change them."
}

# UAC must be on and must ask before a program on your account becomes administrator. If it does not ask, the coding
# agent (which runs as you) could start an elevated process silently and read the verifier's key.
function Assert-UacAsks {
    $key = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'
    $lua = $null
    $prompt = 5
    $secure = 1
    try { $lua = (Get-ItemProperty -Path $key -Name EnableLUA -ErrorAction Stop).EnableLUA } catch { $lua = $null }
    try { $prompt = (Get-ItemProperty -Path $key -Name ConsentPromptBehaviorAdmin -ErrorAction Stop).ConsentPromptBehaviorAdmin } catch { $prompt = 5 }
    try { $secure = (Get-ItemProperty -Path $key -Name PromptOnSecureDesktop -ErrorAction Stop).PromptOnSecureDesktop } catch { $secure = 1 }
    if ($lua -ne 1) { throw 'User Account Control is off (EnableLUA is not 1). Turn it on and restart, or the coding agent could become administrator silently and read the key.' }
    if ($prompt -eq 0) { throw 'UAC is set to elevate without prompting (ConsentPromptBehaviorAdmin = 0). Set it to ask for consent, or the coding agent could become administrator silently and read the key.' }
    # "Always notify" is the prompt on the secure desktop for every change (ConsentPromptBehaviorAdmin 2 and PromptOnSecureDesktop 1).
    $always = ($prompt -eq 2 -and $secure -eq 1)
    if (-not $always) {
        $msg = 'UAC is not on "Always notify". UAC is not a security boundary: at the default level, known auto-elevate bypasses let a program on an administrator account become administrator without a prompt, so the coding agent (which runs as you) could reach the verifier key. Set UAC to "Always notify", or better, do your coding from a standard Windows account (see docs/verifier-app.md).'
        if ($RequireAlwaysNotify) { throw $msg }
        Write-Host "WARNING: $msg" -ForegroundColor Yellow
    }
}

# Every folder on the machine PATH and on the verifier's own PATH is searched when a program starts without a full path,
# so none may be writable by anyone but the allowed writers (the verifier's own PATH folders may be written by the verifier).
function Get-PathFolders([string]$Raw, [string]$ProfileDir) {
    $out = @()
    foreach ($entry in ($Raw -split ';')) {
        $e = $entry.Trim().Trim('"')
        if (-not $e) { continue }
        if ($ProfileDir) {
            # The verifier's own PATH: variables that point into a profile mean the VERIFIER's profile, not the one running this.
            $drive = [System.IO.Path]::GetPathRoot($ProfileDir).TrimEnd('\')
            $homePath = $ProfileDir.Substring($drive.Length)
            $map = @{
                'USERPROFILE'  = $ProfileDir
                'LOCALAPPDATA' = (Join-Path $ProfileDir 'AppData\Local')
                'APPDATA'      = (Join-Path $ProfileDir 'AppData\Roaming')
                'HOMEDRIVE'    = $drive
                'HOMEPATH'     = $homePath
            }
            foreach ($name in @($map.Keys)) {
                $val = [string]$map[$name]
                $e = [regex]::Replace($e, [regex]::Escape("%$name%"), [System.Text.RegularExpressions.MatchEvaluator]{ param($m) $val }, 'IgnoreCase')
            }
            # Machine-wide variables mean the same for everyone.
            $machineWide = @('SYSTEMROOT', 'WINDIR', 'SYSTEMDRIVE', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMDATA', 'COMMONPROGRAMFILES')
            foreach ($m in [regex]::Matches($e, '%([^%]+)%')) {
                if ($machineWide -notcontains $m.Groups[1].Value.ToUpperInvariant()) {
                    throw "The PATH of $UserName holds $($m.Value) in '$entry', which cannot be resolved for that user. Replace it with a full path (or remove it) and run Install again."
                }
            }
        }
        $out += [Environment]::ExpandEnvironmentVariables($e)
    }
    return @($out)
}

function Assert-PathFolderSafe([string]$Folder, [string]$Where, [switch]$AllowVerifier) {
    $probe = $Folder
    $note = ''
    while ($probe -and -not (Test-Path -LiteralPath $probe)) {
        $parent = Split-Path $probe -Parent
        if (-not $parent -or $parent -eq $probe) { $probe = $null; break }
        $probe = $parent
        $note = ' (the folder does not exist yet: checked the nearest existing parent)'
    }
    if (-not $probe) { Write-Host "  skipped $Folder ($Where): no existing parent."; return }
    $bad = @(Get-UnsafeWriters (Get-Acl -LiteralPath $probe) -AllowVerifier:$AllowVerifier)
    if (@($bad).Count -gt 0) {
        throw ("Not safe: the PATH folder $Folder ($Where)$note can be changed by " + ($bad -join ', ') +
            ". Remove it from the PATH or fix its permissions, or the coding agent could plant a program the verifier would run.")
    }
}

function Assert-PathSafe {
    # Raw values: Get-ItemProperty would expand %VAR% with THIS account's environment, so the mapping below would never see them.
    $machineRaw = (Get-Item -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').GetValue('Path', '', 'DoNotExpandEnvironmentNames')
    $machine = @(Get-PathFolders $machineRaw '')
    foreach ($f in $machine) { Assert-PathFolderSafe $f 'machine PATH' }
    Write-Host "Checked $(@($machine).Count) folders of the machine PATH."
    $sid = (Get-VerifierSid).Value
    $hive = "Registry::HKEY_USERS\$sid\Environment"
    $userRaw = $null
    if (Test-Path -LiteralPath $hive) {
        try { $userRaw = (Get-Item -LiteralPath $hive).GetValue('Path', '', 'DoNotExpandEnvironmentNames') } catch { $userRaw = ''; Write-Host "  The verifier's own PATH was not checked: reading it failed ($($_.Exception.Message))." }
    } else {
        Write-Host "  The verifier's own PATH was not checked: its registry hive is not loaded (it is only loaded while that user is signed in)."
    }
    if ($userRaw) {
        $user = @(Get-PathFolders $userRaw $UserProfile)
        foreach ($f in $user) { Assert-PathFolderSafe $f "PATH of $UserName" -AllowVerifier }
        Write-Host "Checked $(@($user).Count) folders of the PATH of $UserName."
    }
}

# Claude Code reads settings, hooks, commands, skills and agents from the verifier's own ~/.claude. Anything there could
# run code or widen what the verifier may do, so Install refuses unless that folder is clean.
function Test-JsonProp($Obj, [string]$Name) {
    return ($null -ne $Obj) -and ($null -ne $Obj.PSObject.Properties[$Name])
}

function Assert-ClaudeConfigClean {
    $dir = Join-Path $UserProfile '.claude'
    foreach ($name in @('settings.json', 'settings.local.json')) {
        $file = Join-Path $dir $name
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { continue }
        $raw = Get-Content -LiteralPath $file -Raw -Encoding UTF8
        if (-not $raw -or -not $raw.Trim()) { continue }
        try { $j = $raw | ConvertFrom-Json -ErrorAction Stop }
        catch { throw "Not safe: $file is not valid JSON, so it cannot be checked. Delete it or fix it." }
        # An allowlist: only top-level keys known to be harmless may be present. Anything else (hooks, env, statusLine,
        # apiKeyHelper, mcpServers, enabledPlugins, sandbox, ...) could run code or widen access, so it refuses.
        $okKeys = @('model', 'permissions', 'theme', 'cleanupPeriodDays', 'includeCoAuthoredBy', 'autoUpdates', 'verbose', 'preferredNotifChannel')
        $found = @()
        foreach ($prop in @($j.PSObject.Properties)) {
            if ($okKeys -notcontains $prop.Name) { $found += $prop.Name }
        }
        if ((Test-JsonProp $j 'permissions') -and ($null -ne $j.permissions)) {
            foreach ($prop in @($j.permissions.PSObject.Properties)) {
                if (@('deny', 'ask', 'defaultMode') -notcontains $prop.Name) { $found += "permissions.$($prop.Name)" }
            }
            if ((Test-JsonProp $j.permissions 'defaultMode') -and "$($j.permissions.defaultMode)" -eq 'bypassPermissions') { $found += 'permissions.defaultMode=bypassPermissions' }
        }
        if (@($found).Count -gt 0) { throw "Not safe: $file sets $($found -join ', '). Only model, theme, cleanupPeriodDays, includeCoAuthoredBy, autoUpdates, verbose, preferredNotifChannel and permissions (deny, ask, defaultMode) are allowed. Remove the other entries (sign in again if needed) and run Install again." }
    }
    foreach ($name in @('CLAUDE.md', 'agents', 'skills', 'commands', 'rules')) {
        $path = Join-Path $dir $name
        if (-not (Test-Path -LiteralPath $path)) { continue }
        $item = Get-Item -LiteralPath $path -Force
        $hasContent = $false
        if ($item.PSIsContainer) { $hasContent = (@(Get-ChildItem -LiteralPath $path -Recurse -Force -File -ErrorAction SilentlyContinue).Count -gt 0) }
        else { $hasContent = ($item.Length -gt 0) }
        if ($hasContent) { throw "Not safe: $path has content. The verifier must not load personal instructions, agents, skills, commands or rules. Delete it and run Install again." }
    }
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
# then set the owner, and only then remove the inherited entries (the administrator running this still holds rights
# while the owner changes). A folder grants (OI)(CI) so what is inside follows. $Accounts may be names or '*S-1-5-...' SIDs.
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
    Invoke-Icacls $Path (@('/setowner', $Owner) + $tree) 'set owner'
    Invoke-Icacls $Path (@('/inheritance:r') + $tree) 'stop inheriting'
    return @($Accounts)
}

# Read ONE item's ACL back: the owner must be Administrators, and only the verifier (never
# Everyone, Users, Authenticated Users, SYSTEM, Administrators or you) may hold an entry, with the verifier present. Get-Acl by name needs only the
# owner's implicit read-permissions right (and a parent the caller can still list), so it works on a locked folder or file.
function Assert-AclSafe([string]$Path, [string]$Verifier) {
    $verifierSid = (Resolve-Sid $Verifier).Value
    $acl = Get-Acl -LiteralPath $Path
    $ownerSid = ([System.Security.Principal.NTAccount]$acl.Owner).Translate([System.Security.Principal.SecurityIdentifier]).Value
    if ($ownerSid -ne $SidAdministrators) { throw "The owner of $Path is $($acl.Owner), not Administrators. Stopping." }
    $seenVerifier = $false
    foreach ($ace in $acl.Access) {
        $sid = $ace.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value
        if ($sid -eq $verifierSid) { $seenVerifier = $true; continue }
        # Exactly the verifier's entries and nothing else (no SYSTEM, no Administrators entry: the owner's implicit rights suffice).
        throw "The ACL of $Path lists $($ace.IdentityReference.Value), who must not have access. Stopping."
    }
    if (-not $seenVerifier) { throw "The ACL of $Path does not list $Verifier. Stopping." }
}

# The secrets folder. The order matters, because once the folder's inheritance is removed only the verifier holds an entry
# and the owner (Administrators) keeps just the owner's implicit right to read and change the permissions: nobody can list
# the folder or read its files' attributes any more. So: (1) lock every file; (2) while the folder can still be listed,
# read each file's ACL back and look for any file that should not be there; (3) lock the folder; (4) read the folder's own
# ACL back by name (it is reached through its parent, which administrators can list). Everything is locked even when a
# check fails, and also when locking one file fails (that failure is noted and the rest and the folder are still locked;
# the problems are thrown at the end). No /T on the folder.
function Lock-SecretsFolder([string]$Verifier, [switch]$RequireKnownFiles) {
    $known = @('operon-verifier.pem', 'gh-token.txt')
    $owner = "*$SidAdministrators"   # owned by the Administrators group, never by Vickey's own account
    $problems = @()
    $items = @()
    try { $items = @(Get-ChildItem -LiteralPath $SecretsDir -Force -Recurse | Sort-Object { $_.FullName.Length } -Descending) } catch { $problems += "Could not list ${SecretsDir}: $($_.Exception.Message)" }
    foreach ($item in $items) {
        try { [void](Set-LockedAcl $item.FullName @($Verifier) $owner) } catch { $problems += "Could not lock $($item.FullName): $($_.Exception.Message)" }
        if ($item.PSIsContainer -or ($known -notcontains $item.Name) -or ($item.DirectoryName -ne $SecretsDir)) {
            $problems += "$SecretsDir holds an unexpected item: $($item.FullName). Run -Step Uninstall first (it deletes the contents of the secrets folder), then run Install again."
        }
    }
    if ($RequireKnownFiles) {
        foreach ($name in $known) {
            if (@($items | Where-Object { $_.Name -eq $name }).Count -eq 0) { $problems += "The secrets folder lacks $name." }
        }
    }
    foreach ($item in $items) {
        try { Assert-AclSafe $item.FullName $Verifier } catch { $problems += "$_" }
    }
    $granted = @($Verifier)
    try { $granted = Set-LockedAcl $SecretsDir @($Verifier) $owner } catch { $problems += "Could not lock ${SecretsDir}: $($_.Exception.Message)" }
    try { Assert-AclSafe $SecretsDir $Verifier } catch { $problems += "$_" }
    if (@($problems).Count -gt 0) { throw ($problems -join ' ') }
    return $granted
}

# The end-of-Install check: the folder's own ACL only (nothing is listed; the files were checked inside the lock).
function Assert-SecretsLocked([string]$Verifier) {
    Assert-AclSafe $SecretsDir $Verifier
}

function Show-Acl([string]$Path) {
    # stderr is dropped, and under 'Stop' PowerShell 5.1 can turn native stderr into a terminating error: relax it here.
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { $lines = @(& icacls.exe $Path 2>$null) } finally { $ErrorActionPreference = $saved }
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
# /A makes the Administrators group the owner (never your own account). Install locks it again right after the files are
# written, and also on every failure path (try/finally).
function Open-SecretsForAdmin {
    if (-not (Test-Path -LiteralPath $SecretsDir)) { return }
    & takeown.exe /F $SecretsDir /A /R /D Y | Out-Null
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
    # -ErrorAction Stop: a failed read (for example an orphaned account in the group) must not look like "not a member".
    try { $admins = @(Get-LocalGroupMember -SID $SidAdministrators -ErrorAction Stop | Where-Object { $_.Name -like "*\$UserName" }) }
    catch { throw "Could not read the Administrators group ($_). Remove orphaned accounts from it (lusrmgr.msc) and run this step again." }
    if (@($admins).Count -gt 0) {
        Remove-LocalGroupMember -SID $SidAdministrators -Member $UserName
        Write-Host "Removed '$UserName' from Administrators."
    }
    # A normal user is a member of Users (by SID, so it works in any language of Windows), also if the account already existed.
    try { $inUsers = @(Get-LocalGroupMember -SID $SidUsers -ErrorAction Stop | Where-Object { $_.Name -like "*\$UserName" }) }
    catch { throw "Could not read the Users group ($_). Remove orphaned accounts from it (lusrmgr.msc) and run this step again." }
    if (@($inUsers).Count -eq 0) {
        Add-LocalGroupMember -SID $SidUsers -Member $UserName
        Write-Host "Added '$UserName' to the Users group."
    } else {
        Write-Host "'$UserName' is already in the Users group."
    }
    Write-Host ''
    Write-Host 'FIRST close VS Code and Claude Code (the coding agent) completely, and keep them closed until -Step Install has finished.'
    Write-Host 'The coding agent runs as you and must not be running while the verifier signs in and its key is stored.'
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
    Assert-PathSafe
    Assert-ClaudeConfigClean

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

    Assert-TreeNotWritableByOthers $gitDir
    Assert-ProgramSafe $gitExe
    Assert-ProgramSafe $opensslExe
    $pyDir = Split-Path $python -Parent
    Assert-ProgramSafe $python
    Assert-TreeNotWritableByOthers $pyDir   # every file under the Python folder, site-packages included: a planted module would run
    # claude.exe lives in the verifier's own profile, so the verifier itself may write there (nobody else may).
    Assert-ProgramSafe $claude -AllowVerifier
    Assert-TreeNotWritableByOthers (Split-Path $claude -Parent) -AllowVerifier

    foreach ($dir in @($Home2, $SecretsDir, $StateDir, $BinDir)) {
        if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    }

    # The token is asked for before anything is opened. Then the folder is opened, filled and locked again at once, and the
    # lock also runs if anything fails on the way (try/finally), so the key is never left in a folder you own.
    $verifier = "$env:COMPUTERNAME\$UserName"
    $token = Read-SecureText 'Read-only GitHub token (fine-grained, public repos only)'
    if (-not $token) { throw 'The token is empty.' }
    $pemCopy = Join-Path $SecretsDir 'operon-verifier.pem'
    Open-SecretsForAdmin
    $firstError = $null
    $lockError = $null
    try {
        Copy-Item -LiteralPath $PemPath -Destination $pemCopy -Force
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $pemCopy).Hash -ne (Get-FileHash -Algorithm SHA256 -LiteralPath $PemPath).Hash) {
            throw 'The stored copy of the key does not match your .pem file (SHA256 differs). Nothing was deleted.'
        }
        Write-Utf8NoBom (Join-Path $SecretsDir 'gh-token.txt') $token
        $token = $null
    } catch {
        $firstError = $_
    } finally {
        try { $secretsGranted = Lock-SecretsFolder $verifier -RequireKnownFiles } catch { $lockError = $_ }
    }
    # Report the real cause first; the lock's own complaint (for example a missing file) is only a consequence.
    if ($firstError -and $lockError) { throw "$($firstError.Exception.Message) (Also, while locking the secrets folder: $($lockError.Exception.Message))" }
    if ($firstError) { throw $firstError }
    if ($lockError) { throw $lockError }
    Assert-NoCurrentUser $SecretsDir $secretsGranted
    Assert-SecretsLocked $verifier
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
        top_review_model = 'opus'    # never Fable: in -p mode it can bill usage credits without asking
    }
    if (Test-Path $gitBash) { $config['git_bash'] = $gitBash }
    Write-Utf8NoBom $ConfigPath ($config | ConvertTo-Json)

    # ACLs. Administrators own the secrets folder, and only the verifier holds an entry: nobody else, not even
    # Administrators or SYSTEM, can read it by default. (An elevated administrator can still take ownership and grant themselves access: Windows allows that.
    # The aim is to keep the coding agent, which runs as you without elevation, out.)
    $shared = @($verifier, "*$SidSystem", "*$SidAdministrators")
    [void](Set-LockedAcl $Home2 $shared $verifier)                       # the folder itself; its children are locked next
    [void](Set-LockedAcl $BinDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $StateDir $shared $verifier -Recurse)
    [void](Set-LockedAcl $ConfigPath $shared $verifier)
    foreach ($locked in @($Home2, $BinDir, $StateDir, $ConfigPath)) { Assert-AclHolds $locked $shared }
    # The secrets folder was locked right after the key was stored; read it back once more now that everything is done.
    Assert-SecretsLocked $verifier
    Write-Host 'Secrets folder ACL (read back): owner Administrators; only the verifier has access.'
    Show-Acl $SecretsDir

    # The scheduled task: every IntervalMinutes, as the verifier, never as Vickey.
    $cred = Get-Credential -UserName $verifier -Message "Windows password of $UserName (for the scheduled task)"
    if ($null -eq $cred) { throw 'The password window was cancelled, so the scheduled task was not registered. Run -Step Install again.' }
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
    if ($KeepPem) {
        Write-Host "Kept your own copy of the key (-KeepPem): $PemPath. Anything that runs as you can read it; delete it when you can."
    } else {
        # The stored copy was verified identical above. Remove-Item deletes the file for good (it does not use the Recycle Bin).
        Remove-Item -LiteralPath $PemPath -Force
        Write-Host "Deleted your own copy of the key: $PemPath (the verified copy is in the locked secrets folder)."
    }
    Write-Host 'Then run -Step Check. You can open VS Code and Claude Code again.'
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
    $skipped = Join-Path $StateDir 'skipped.txt'
    if (Test-Path -LiteralPath $skipped) {
        Write-Host ''
        Write-Host "Heads the verifier gave up on ($skipped; delete state\attempts.json to try them again, or push a new commit):"
        Get-Content -LiteralPath $skipped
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
        $firstError = $null
        $lockError = $null
        try {
            Get-ChildItem -LiteralPath $SecretsDir -Force | Remove-Item -Recurse -Force
        } catch {
            $firstError = $_
        } finally {
            if (@(Get-ChildItem -LiteralPath $SecretsDir -Force -ErrorAction SilentlyContinue).Count -gt 0) {
                # a failed delete must not leave files open to you
                try { [void](Lock-SecretsFolder "$env:COMPUTERNAME\$UserName") } catch { $lockError = $_ }
            }
        }
        if ($firstError -and $lockError) { throw "$($firstError.Exception.Message) (Also, while locking the secrets folder: $($lockError.Exception.Message))" }
        if ($firstError) { throw $firstError }
        if ($lockError) { throw $lockError }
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
