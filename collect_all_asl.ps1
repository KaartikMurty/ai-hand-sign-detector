# Static ASL letters (J and Z need motion, added later)
foreach ($L in "A","B","C","D","E","F","G","H","I","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y") {
    Write-Host "Next sign: $L - get ready"
    Start-Sleep -Seconds 2
    python collect_data.py --language asl --label $L --samples 300
}
