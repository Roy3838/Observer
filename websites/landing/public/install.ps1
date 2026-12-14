<#
.SYNOPSIS
    Install Observer (the desktop app and its `observe` CLI) on Windows.

.DESCRIPTION
    irm https://observer-ai.com/install.ps1 | iex

    Settings, as environment variables:
      OBSERVER_VERSION    install this release instead of the latest, e.g. 3.3.6
      OBSERVER_NO_START   set to 1 to not open Observer when the install finishes
      OBSERVER_SETUP      1, 2 or 3 to pick the setup without being asked (1: sign in + local
                          decision model, 2: sign in + cloud, 3: local, no sign-in); 0 skips it

    $env:OBSERVER_VERSION = "3.3.6"; irm https://observer-ai.com/install.ps1 | iex

    On macOS and Linux:  curl -fsSL https://observer-ai.com/install.sh | sh
#>

# Everything runs inside this script block: a download cut off halfway doesn't parse, so nothing
# runs, and none of these variables or settings stay behind in your PowerShell session.
& {
    Set-StrictMode -Version Latest
    $ErrorActionPreference = 'Stop'
    # Invoke-WebRequest is many times slower while it draws a progress bar
    $ProgressPreference = 'SilentlyContinue'

    $RepoUrl = 'https://github.com/Roy3838/Observer'
    # Observer's Windows builds are signed through SignPath (sign-windows in .github/workflows/release.yml)
    $Signer = 'O=SignPath Foundation'

    # Where the NSIS installer put Observer, from its uninstall entry (written by Tauri's
    # installer.nsi; Tauri installs per user by default, so HKCU first).
    function Get-ObserverInstallDir {
        foreach ($root in 'HKCU:', 'HKLM:') {
            $key = "$root\Software\Microsoft\Windows\CurrentVersion\Uninstall\Observer"
            if (-not (Test-Path $key)) { continue }
            $entry = Get-ItemProperty -Path $key
            $location = $entry.PSObject.Properties['InstallLocation']
            if ($location -and $location.Value) {
                $dir = $location.Value.Trim('"')
                if (Test-Path $dir) { return $dir }
            }
            $uninstaller = $entry.PSObject.Properties['UninstallString']
            if ($uninstaller -and $uninstaller.Value) {
                $dir = Split-Path -Parent $uninstaller.Value.Trim('"')
                if (Test-Path $dir) { return $dir }
            }
        }
        $default = Join-Path $env:LOCALAPPDATA 'Observer'
        if (Test-Path $default) { return $default }
        return $null
    }

    try {
        if (-not [Environment]::Is64BitOperatingSystem) {
            throw 'Observer needs 64-bit Windows.'
        }
        if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
            Write-Warning "There's no ARM64 build of Observer yet. Installing the x64 build, which Windows 11 runs under emulation."
        }

        # Windows PowerShell 5.1 can default to TLS 1.0, which GitHub refuses
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

        if ($env:OBSERVER_VERSION) {
            $version = $env:OBSERVER_VERSION.TrimStart('v')
        } else {
            try {
                $response = Invoke-WebRequest -Uri "$RepoUrl/releases/latest/download/latest.json" -UseBasicParsing
                # GitHub serves it as application/octet-stream, which some PowerShell versions return as bytes
                $text = if ($response.Content -is [byte[]]) { [Text.Encoding]::UTF8.GetString($response.Content) } else { $response.Content }
                $version = ($text | ConvertFrom-Json).version
            } catch {
                throw "Couldn't find the latest Observer version. Check your connection to github.com and try again. ($_)"
            }
        }
        if ($version -notmatch '^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$') {
            throw "'$version' isn't an Observer version."
        }

        $asset = "Observer_${version}_x64-setup.exe"
        $tmp = Join-Path ([IO.Path]::GetTempPath()) ('observer-install-' + [guid]::NewGuid())
        New-Item -ItemType Directory -Path $tmp | Out-Null
        try {
            $installer = Join-Path $tmp $asset
            Write-Host "Downloading Observer $version..."
            Invoke-WebRequest -Uri "$RepoUrl/releases/download/v$version/$asset" -OutFile $installer -UseBasicParsing

            # The Authenticode hash covers the whole installer, so this also catches a damaged download.
            # SignPath Foundation signs many open-source projects, so the signer alone doesn't prove it's
            # Observer; the download coming from Observer's GitHub releases does that part.
            $signature = Get-AuthenticodeSignature -FilePath $installer
            if ($signature.Status -ne 'Valid') {
                throw "The installer's signature isn't valid ($($signature.Status)), so it wasn't run."
            }
            $subject = $signature.SignerCertificate.Subject
            if ($subject -notmatch "(^|, )$([regex]::Escape($Signer))(,|$)") {
                throw "The installer is signed by an unexpected publisher ($subject), so it wasn't run."
            }

            Write-Host 'Installing...'
            $process = Start-Process -FilePath $installer -ArgumentList '/S' -PassThru
            # Reading the handle keeps ExitCode available after the process exits. Waiting on the
            # process itself, not with -Wait, which would also wait for an Observer it starts.
            $null = $process.Handle
            $process.WaitForExit()
            if ($process.ExitCode -ne 0) {
                throw "The installer failed (exit code $($process.ExitCode))."
            }
        } finally {
            Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        }

        $dir = Get-ObserverInstallDir
        if (-not $dir) {
            throw "Observer was installed, but its folder couldn't be found. Open Observer once to set up the observe CLI."
        }

        # Puts `observe` on PATH and records where the app is
        $observe = Join-Path $dir 'observe.exe'
        Write-Host ''
        & $observe install
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'Setting up the observe CLI failed; Observer will retry when you open it.'
        }

        # Make `observe` work in this window too, not only in new ones
        $cliDir = Join-Path $env:LOCALAPPDATA 'Programs\Observer'
        if ((Test-Path (Join-Path $cliDir 'observe.exe')) -and (($env:Path -split ';') -notcontains $cliDir)) {
            $env:Path = "$cliDir;$env:Path"
        }

        Write-Host ''
        Write-Host "$([char]0x2705) Observer $version is installed." -ForegroundColor Green

        # Choose how Observer decides what's on screen (`observe setup`): ask when someone is at
        # the console, take OBSERVER_SETUP when given, and otherwise (an agent running this) print
        # the three choices. Skipped when already set up.
        if (-not ((& $observe setup --status --json 2>$null) -match '"needs_setup":false')) {
            $flags = switch ($env:OBSERVER_SETUP) {
                '1' { @('--local', '--login') }
                '2' { @('--cloud') }
                '3' { @('--local') }
                default { @() }
            }
            if ($env:OBSERVER_SETUP -notin @('0', 'skip')) {
                Write-Host ''
                & $observe setup @flags
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "Setup didn't finish. Run 'observe setup' to try again."
                }
            }
        }

        if (-not $env:OBSERVER_NO_START) {
            $app = Join-Path $dir 'observer.exe'
            if (Test-Path $app) { Start-Process -FilePath $app }
        }
    } catch {
        # Reported instead of rethrown or exit: under `irm | iex`, exit would close the user's window
        Write-Host "Error: $($_.Exception.Message)" -ForegroundColor Red
    }
}
