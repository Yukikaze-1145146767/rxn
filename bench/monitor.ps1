param([Parameter(Mandatory)][string]$OutputFile, [int]$Seconds = 600)
$ErrorActionPreference = 'Stop'
[Globalization.CultureInfo]::CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
$cpu = 'Processor Information'
$thermal = 'Thermal Zone Information'
$zone = '\_TZ.THRM'
$clock = [Diagnostics.PerformanceCounter]::new($cpu, '% Processor Performance', '_Total')
$busy = [Diagnostics.PerformanceCounter]::new($cpu, '% Processor Time', '_Total')
$limit = [Diagnostics.PerformanceCounter]::new($cpu, '% Performance Limit', '_Total')
$flags = [Diagnostics.PerformanceCounter]::new($cpu, 'Performance Limit Flags', '_Total')
$mhz = [Diagnostics.PerformanceCounter]::new($cpu, 'Processor Frequency', '_Total')
$temp = [Diagnostics.PerformanceCounter]::new($thermal, 'High Precision Temperature', $zone)
$reason = [Diagnostics.PerformanceCounter]::new($thermal, 'Throttle Reasons', $zone)
$null = $clock.NextValue(), $busy.NextValue()
$end = [DateTime]::UtcNow.AddSeconds($Seconds)
$out = [IO.StreamWriter]::new($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputFile))
try {
    $out.AutoFlush = $true
    $out.WriteLine('unix_ms,nominal_mhz,performance_pct,estimated_mhz,busy_pct,limit_pct,limit_flags,thrm_c,thrm_reasons')
    do {
        Start-Sleep -Milliseconds 500
        $performance = $clock.NextValue()
        $base = $mhz.RawValue
        $out.WriteLine(('{0},{1},{2:F2},{3:F0},{4:F2},{5},{6},{7:F2},{8}' -f
            [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(), $base, $performance,
            ($base * $performance / 100), $busy.NextValue(), $limit.RawValue, $flags.RawValue,
            ($temp.RawValue / 10 - 273.15), $reason.RawValue))
    } while ([DateTime]::UtcNow -lt $end -and !(Test-Path -LiteralPath "$OutputFile.stop"))
} finally {
    $out.Dispose()
}
