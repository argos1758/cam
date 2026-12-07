@echo off
setlocal EnableDelayedExpansion
title Escaner de Red Rapido (192.168.1.1 - 192.168.1.254)
color 0A

set "SUBNET=192.168.1"
set "TEMP_DIR=%TEMP%\netscan_%RANDOM%"
set "REPORT=resumen_red_%DATE:/=-%_%TIME::=-%.txt"
set "REPORT=%REPORT: =0%"

mkdir "%TEMP_DIR%" 2>nul

echo ============================================================================
echo   ESCANER DE RED LOCAL TIPO NMAP - SEGMENTO %SUBNET%.0/24
echo   Modo: Paralelo Rapido + Resolucion NetBIOS/DNS + Escaneo de Puertos
echo ============================================================================
echo.
echo [1/3] Lanzando pings en paralelo a las 254 direcciones IP...

for /L %%i in (1,1,254) do (
    start /B "" cmd /c "ping -n 1 -w 180 %SUBNET%.%%i | findstr /I "TTL=" >nul && echo %SUBNET%.%%i > "%TEMP_DIR%\host_%%i.txt""
)

:: Esperar a que finalicen los hilos en segundo plano
timeout /t 3 /nobreak >nul

echo [2/3] Analizando hosts activos, nombres, metadata y puertos abiertos...
echo.

> "%REPORT%" (
    echo ============================================================================
    echo   REPORTE DE ESCANEO DE RED - SEGMENTO %SUBNET%.0/24
    echo   Fecha y Hora: %DATE% %TIME%
    echo ============================================================================
    echo.
)

set /a TOTAL_HOSTS=0

for /L %%i in (1,1,254) do (
    if exist "%TEMP_DIR%\host_%%i.txt" (
        set /a TOTAL_HOSTS+=1
        set "IP=%SUBNET%.%%i"
        set "HOSTNAME=Desconocido"
        set "TTL_VAL=N/A"
        set "OS_GUESS=Desconocido"
        set "MAC_ADDR=N/A"
        set "OPEN_PORTS="

        :: 1. Obtener TTL para estimar Sistema Operativo
        for /f "tokens=3 delims==" %%t in ('ping -n 1 -w 250 !IP! ^| findstr /I "TTL="') do (
            for /f "tokens=1 delims= " %%x in ("%%t") do set "TTL_VAL=%%x"
        )
        if !TTL_VAL! LEQ 64 (
            set "OS_GUESS=Linux / Unix / IoT / Movil (TTL=!TTL_VAL!)"
        ) else if !TTL_VAL! LEQ 128 (
            set "OS_GUESS=Windows (TTL=!TTL_VAL!)"
        ) else (
            set "OS_GUESS=Dispositivo de Red / Router / Cisco (TTL=!TTL_VAL!)"
        )

        :: 2. Resolucion de Nombre (Ping -a / DNS Inverso)
        for /f "tokens=2 delims= " %%h in ('ping -a -n 1 -w 250 !IP! ^| findstr /I "Haciendo Pinging"') do (
            if not "%%h"=="!IP!" set "HOSTNAME=%%h"
        )

        :: 3. Metadata NetBIOS / MAC mediante nbtstat (Sin usar arp -a)
        for /f "tokens=1" %%n in ('nbtstat -A !IP! 2^>nul ^| findstr /I "<00>" ^| findstr /I "UNIQUE"') do (
            if "!HOSTNAME!"=="Desconocido" set "HOSTNAME=%%n"
        )
        for /f "tokens=4 delims= " %%m in ('nbtstat -A !IP! 2^>nul ^| findstr /I "MAC"') do (
            set "MAC_ADDR=%%m"
        )

        :: 4. Escaneo rapido de puertos TCP comunes mediante PowerShell integrado
        for /f "delims=" %%p in ('powershell -NoProfile -Command "$ports=@(21,22,23,25,53,80,110,135,139,143,443,445,1433,3306,3389,5432,5900,8080,8443); $open=@(); foreach($port in $ports){ $t=New-Object Net.Sockets.TcpClient; $ar=$t.BeginConnect('!IP!',$port,$null,$null); if($ar.AsyncWaitHandle.WaitOne(120,$false)){ try{$t.EndConnect($ar); $open+=$port}catch{} }; $t.Close() }; if($open.Count -gt 0){$open -join ', '}else{'Ninguno comun'}"') do (
            set "OPEN_PORTS=%%p"
        )

        :: Mostrar en consola
        echo ----------------------------------------------------------------------------
        echo [+] HOST ACTIVO : !IP!
        echo     Nombre      : !HOSTNAME!
        echo     SO Estimado : !OS_GUESS!
        echo     MAC NetBIOS : !MAC_ADDR!
        echo     Puertos TCP : !OPEN_PORTS!

        :: Guardar en el archivo de resumen
        >> "%REPORT%" (
            echo ----------------------------------------------------------------------------
            echo [+] HOST ACTIVO : !IP!
            echo     Nombre      : !HOSTNAME!
            echo     SO Estimado : !OS_GUESS!
            echo     MAC NetBIOS : !MAC_ADDR!
            echo     Puertos TCP : !OPEN_PORTS!
        )
    )
)

echo.
echo ============================================================================
echo [3/3] RESUMEN FINAL
echo       Total de equipos detectados : !TOTAL_HOSTS!
echo       Reporte guardado en         : %REPORT%
echo ============================================================================

>> "%REPORT%" (
    echo.
    echo ============================================================================
    echo RESUMEN FINAL: !TOTAL_HOSTS! equipos activos detectados en %SUBNET%.0/24
    echo ============================================================================
)

:: Limpiar archivos temporales
rmdir /S /Q "%TEMP_DIR%" 2>nul

echo.
pause