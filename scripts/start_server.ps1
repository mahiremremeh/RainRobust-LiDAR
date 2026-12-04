param([int]$Port = 2000)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root '.runtime'
$server = Get-ChildItem -LiteralPath $runtime -Recurse -Filter 'CarlaUE4.exe' -File | Select-Object -First 1
if (!$server) { throw 'Extract CARLA into .runtime first.' }
$running = Get-Process -Name 'CarlaUE4-Win64-Shipping' -ErrorAction SilentlyContinue
if ($running) { throw 'An existing CARLA process is running. Use the dedicated existing server or stop it first.' }
$process = Start-Process -FilePath $server.FullName -WorkingDirectory $server.DirectoryName -WindowStyle Hidden -ArgumentList "-quality-level=Low -RenderOffScreen -nosound -carla-rpc-port=$Port" -PassThru
Write-Output "Started CARLA launcher PID $($process.Id), RPC port $Port."
