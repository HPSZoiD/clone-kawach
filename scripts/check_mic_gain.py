import subprocess, re

# Check Windows audio device properties via PowerShell
result = subprocess.run([
    'powershell', '-Command',
    'Get-ItemProperty -Path "HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\MMDevices\\Audio\\Capture" -ErrorAction SilentlyContinue | ForEach-Object { $_.PSChildName }'
], capture_output=True, text=True)
print("MMDevices Capture:", result.stdout[:200], result.stderr[:100])

# Try to get mic boost level
result2 = subprocess.run([
    'powershell', '-Command',
    'Get-ItemProperty -Path "HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\MMDevices\\Audio\\Capture\\*" -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -like "*{1BEF0D87-C307-4F69-9D09-6F3F3E4E3D4E}*" -or $_.PSChildName -like "*AB13X*" } | ForEach-Object { $_.PSChildName + " : " + ($_.FxDeviceFormat ? $_.FxDeviceFormat : "no format") }'
], capture_output=True, text=True)
print("AB13X key:", result2.stdout[:500], result2.stderr[:100])
