Get-CimInstance Win32_Process | ? { ($_.Name -eq 'tail.exe' -or $_.Name -eq 'grep.exe') -and $_.CommandLine -match 'log.jsonl' } | % { taskkill /PID $_.ProcessId /F 2>$null | Out-Null }
