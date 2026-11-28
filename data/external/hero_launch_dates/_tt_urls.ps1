param([string]$Query)
$ua='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
$u='https://so.toutiao.com/search?keyword='+[uri]::EscapeDataString($Query)
$r=Invoke-WebRequest -Uri $u -UseBasicParsing -Headers @{'User-Agent'=$ua} -TimeoutSec 35
$c=[string]$r.Content
$set=@{}
foreach($m in [regex]::Matches($c,'h5_url=([^&"'' ]+)')){
  $v=[uri]::UnescapeDataString($m.Groups[1].Value)
  if($v -notmatch 'toutiao|zlink|snssdk|bytedance'){ $set[$v]=1 }
}
Write-Output "URLS $($set.Count)"
$set.Keys | ForEach-Object { Write-Output $_ }
