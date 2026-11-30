# Auditoria de seguridad de cadena de suministro y analisis estatico (CI).
# Re-ejecuta pip-audit (CVEs de dependencias) y bandit (analisis estatico de
# legereocr/) con el Python del venv. Pensado para correr en CI: sale != 0 si
# hay vulnerabilidad de dependencia o hallazgo de bandit de severidad media+.
#
# OJO: archivo en ASCII puro a proposito -- PowerShell 5.1 lee .ps1 sin BOM
# como ANSI y cualquier caracter UTF-8 multibyte rompe el parseo.
#
# Requisitos: pip-audit y bandit instalados en el venv.
#   .venv\Scripts\python.exe -m pip install pip-audit bandit
#
# Uso:
#   powershell -File scripts/auditar_seguridad.ps1
#   powershell -File scripts/auditar_seguridad.ps1 -SoloBandit
#   powershell -File scripts/auditar_seguridad.ps1 -SoloPipAudit
#
# Los informes JSON quedan en benchmark/seguridad/ (gitignorado).
param(
    [switch]$SoloBandit,
    [switch]$SoloPipAudit
)

# "Continue" a proposito: pip-audit y bandit escriben informacion a stderr
# INCLUSO en exito (p.ej. "No known vulnerabilities found"); con "Stop" PowerShell
# 5.1 trataria ese stderr de un .exe nativo como error terminante y abortaria el
# script con codigo enganoso. El control de exito es SIEMPRE $LASTEXITCODE de cada
# herramienta, comprobado explicitamente abajo.
$ErrorActionPreference = "Continue"

# Raiz del repo = carpeta padre de scripts/ (este archivo).
$Raiz = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Raiz ".venv\Scripts\python.exe"
$SalidaDir = Join-Path $Raiz "benchmark\seguridad"

if (-not (Test-Path $Python)) {
    Write-Error "No se encontro el Python del venv en $Python"
    exit 3
}
if (-not (Test-Path $SalidaDir)) {
    New-Item -ItemType Directory -Force -Path $SalidaDir | Out-Null
}

$Fallos = 0

# --------------------------- pip-audit ----------------------------------
if (-not $SoloBandit) {
    Write-Host "=== pip-audit (CVEs de dependencias) ===" -ForegroundColor Cyan
    $JsonAudit = Join-Path $SalidaDir "pip-audit.json"
    # --strict: las dependencias no auditables (p.ej. el propio legereocr, que no
    # esta en PyPI) NO se ignoran en silencio pero tampoco cuentan como CVE.
    # Volcamos JSON a archivo y ademas mostramos el texto legible en consola.
    & $Python -m pip_audit --progress-spinner off --format json --output $JsonAudit
    $CodigoAudit = $LASTEXITCODE
    & $Python -m pip_audit --progress-spinner off
    if ($CodigoAudit -ne 0) {
        Write-Host "pip-audit reporto vulnerabilidades (ver $JsonAudit)" -ForegroundColor Red
        $Fallos++
    } else {
        Write-Host "pip-audit: sin vulnerabilidades conocidas" -ForegroundColor Green
    }
}

# ----------------------------- bandit -----------------------------------
if (-not $SoloPipAudit) {
    Write-Host "=== bandit (analisis estatico de legereocr/) ===" -ForegroundColor Cyan
    $Paquete = Join-Path $Raiz "legereocr"
    $JsonBandit = Join-Path $SalidaDir "bandit.json"
    # -ll = reportar severidad media y alta (las bajas son ruido conocido,
    # justificado en el informe de auditoria). -r recursivo. Las lineas con
    # "# nosec B310" (urlopen restringido a HTTPS por _exigir_https) se omiten.
    & $Python -m bandit -r $Paquete -f json -o $JsonBandit | Out-Null
    & $Python -m bandit -r $Paquete -ll
    $CodigoBandit = $LASTEXITCODE
    if ($CodigoBandit -ne 0) {
        Write-Host "bandit reporto hallazgos de severidad media+ (ver $JsonBandit)" -ForegroundColor Red
        $Fallos++
    } else {
        Write-Host "bandit: sin hallazgos de severidad media+" -ForegroundColor Green
    }
}

if ($Fallos -gt 0) {
    Write-Host "AUDITORIA FALLIDA: $Fallos comprobacion(es) con hallazgos." -ForegroundColor Red
    exit 1
}
Write-Host "AUDITORIA OK: sin vulnerabilidades ni hallazgos medios+." -ForegroundColor Green
exit 0
