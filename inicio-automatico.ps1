# Arranque automatico de Clipper al iniciar sesion en Windows (solo para tu usuario).
#
#   Activar:  powershell -ExecutionPolicy Bypass -File inicio-automatico.ps1
#   Quitar:   powershell -ExecutionPolicy Bypass -File inicio-automatico.ps1 -Quitar
#
# Crea (o borra) un acceso directo en tu carpeta "Inicio" que ejecuta iniciar.bat minimizado y sin
# abrir el navegador. No necesita permisos de administrador.
param([switch]$Quitar)

$startup = [Environment]::GetFolderPath('Startup')
$lnk = Join-Path $startup 'Clipper.lnk'

if ($Quitar) {
    if (Test-Path $lnk) { Remove-Item $lnk -Confirm:$false; Write-Output "Quitado: $lnk" }
    else { Write-Output 'No estaba activado.' }
    exit 0
}

$bat = Join-Path $PSScriptRoot 'iniciar.bat'
if (-not (Test-Path $bat)) { Write-Error "No encuentro $bat"; exit 1 }

$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($lnk)
$sc.TargetPath = $bat
$sc.Arguments = '--sin-navegador'
$sc.WorkingDirectory = $PSScriptRoot
$sc.WindowStyle = 7  # minimizado
$sc.Description = 'Clipper: panel web y worker'
$sc.Save()
Write-Output "Activado: Clipper arrancara al iniciar sesion ($lnk)."
Write-Output 'Panel: http://127.0.0.1:8000'
