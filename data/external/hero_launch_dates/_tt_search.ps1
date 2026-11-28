param([Parameter(Mandatory=$true)][string]$Query, [int]$Count = 12)
$ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
$url = 'https://so.toutiao.com/search?keyword=' + [uri]::EscapeDataString($Query)
try { $r = Invoke-WebRequest -Uri $url -UseBasicParsing -Headers @{'User-Agent'=$ua} -TimeoutSec 30; $c=[string]$r.Content }
catch { Write-Output "FETCH_ERR $($_.Exception.Message)"; exit }

function Get-BalancedJson([string]$s, [int]$start){
  $depth=0; $inStr=$false; $esc=$false
  for($i=$start;$i -lt $s.Length;$i++){
    $ch=$s[$i]
    if($inStr){ if($esc){$esc=$false} elseif($ch -eq '\'){$esc=$true} elseif($ch -eq '"'){$inStr=$false}; continue }
    if($ch -eq '"'){$inStr=$true}
    elseif($ch -eq '{'){$depth++}
    elseif($ch -eq '}'){$depth--; if($depth -eq 0){return $s.Substring($start,$i-$start+1)}}
  }
  return $null
}

$seen=@{}; $n=0
foreach($line in ($c -split "`n")){
  if($line -notmatch 'T\.qf \|\| T\.flow\)\.call\(T,\{ data:'){continue}
  $idx=$line.IndexOf('data:'); $b=$line.IndexOf('{',$idx)
  if($b -lt 0){continue}
  $js=Get-BalancedJson $line $b
  if(-not $js){continue}
  try{$o=$js|ConvertFrom-Json}catch{continue}
  $title=$o.display.title.text
  if(-not $title){continue}
  $summary=$o.display.summary.text
  if(-not $summary){$summary=$o.display.emphasized.summary}
  $hu=$o.info.h5_url
  if(-not $hu){$hu=$o.info.url}
  if($hu -and $hu -match 'h5_url=([^&]+)'){$hu=[uri]::UnescapeDataString($Matches[1])}
  $key=$title
  if($seen.ContainsKey($key)){continue}; $seen[$key]=1; $n++
  Write-Output ("### [{0}] {1}" -f $n,$title)
  Write-Output ("URL: " + $hu)
  Write-Output ("SUM: " + $summary)
  Write-Output ""
  if($n -ge $Count){break}
}
if($n -eq 0){Write-Output "NO_RESULTS len=$($c.Length)"}
