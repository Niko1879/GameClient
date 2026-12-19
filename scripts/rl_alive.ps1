$p = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$loop = @($p | ? { $_.CommandLine -match "rl_vs_ai.py', 'run'" }).Count
$guard = @($p | ? { $_.CommandLine -match 'ram_guard' }).Count
"$([int]($loop -gt 0)) $([int]($guard -gt 0))"
