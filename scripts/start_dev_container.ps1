param(
    [switch]$Build,
    [switch]$Shell
)

$ErrorActionPreference = "Stop"

function Assert-DockerReady {
    Write-Host "Checking Docker engine..."
    docker version | Out-Host
}

try {
    Assert-DockerReady
} catch {
    Write-Error @"
Docker is not responding from this shell.

Try this from an Administrator PowerShell, then reopen Docker Desktop:

  wsl --shutdown
  Restart-Service com.docker.service

Then wait until Docker Desktop says it is running and retry:

  powershell -ExecutionPolicy Bypass -File scripts/start_dev_container.ps1 -Build -Shell

Original error:
$($_.Exception.Message)
"@
    exit 1
}

if ($Build) {
    docker compose build
}

docker compose up -d drug-trafficking-dev
docker compose ps

if ($Shell) {
    docker exec -it drug-trafficking-dev bash
} else {
    Write-Host ""
    Write-Host "Container is ready. Open a shell with:"
    Write-Host "  docker exec -it drug-trafficking-dev bash"
}
