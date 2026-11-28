param([string]$Query, [string]$TitleMatch)
$ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
$url='https://so.toutiao.com/search?keyword='+[uri]::EscapeDataString($Query)
$r=Invoke-WebRequest -Uri $url -UseBasicParsing -Headers @{'User-Agent'=$ua} -TimeoutSec 40
$c=[string]$r.Content
function GBJ([string]$s,[int]$st){$d=0;$ins=$false;$e=$false;for($i=$st;$i -lt $s.Length;$i++){$ch=$s[$i];if($ins){if($e){$e=$false}elseif($ch -eq '\'){$e=$true}elseif($ch -eq '"'){$ins=$false};continue};if($ch -eq '"'){$ins=$true}elseif($ch -eq '{'){$d++}elseif($ch -eq '}'){$d--;if($d -eq 0){return $s.Substring($st,$i-$st+1)}}}}
foreach($line in ($c -split "`n")){
 if($line -notmatch 'T\.qf \|\| T\.flow\)\.call\(T,\{ data:'){continue}
 $idx=$line.IndexOf('data:');$b=$line.IndexOf('{',$idx);$js=GBJ $line $b
 if(-not $js){continue}
 try{$o=$js|ConvertFrom-Json}catch{continue}
 $t=$o.display.title.text
 if(-not $t){continue}
 if($TitleMatch -and $t -notlike "*$TitleMatch*"){continue}
 Write-Output "TITLE: $t"
 Write-Output "INFO PROPS: $(($o.info.PSObject.Properties.Name) -join ',')"
 Write-Output ($o.info | ConvertTo-Json -Depth 6)
 Write-Output "======"
}
