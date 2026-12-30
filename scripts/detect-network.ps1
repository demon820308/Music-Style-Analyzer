<#
.SYNOPSIS
  Probe direct HuggingFace connectivity when no proxy is configured,
  and emit China mirror env vars (KEY=VALUE) for automatic fallback.
  Adapted from F:\ACE-Music\scripts\detect-network.ps1.
#>
[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$ProgressPreference = "SilentlyContinue"

if ($env:HTTP_PROXY -or $env:HTTPS_PROXY -or $env:http_proxy -or $env:https_proxy) {
    exit 0
}

function Test-UrlOk([string]$Url, [int]$TimeoutSec = 4) {
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec $TimeoutSec -MaximumRedirection 5
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 400)
    } catch {
        return $false
    }
}

if (-not (Test-UrlOk "https://huggingface.co" 4)) {
    if (-not $env:MSA_MODEL_SOURCE) {
        Write-Output "MSA_MODEL_SOURCE=modelscope"
    }
    if (-not $env:HF_ENDPOINT) {
        Write-Output "HF_ENDPOINT=https://hf-mirror.com"
    }
    if (-not $env:UV_INDEX_URL -and -not $env:UV_DEFAULT_INDEX) {
        $pypi = "https://pypi.tuna.tsinghua.edu.cn/simple"
        if (-not (Test-UrlOk $pypi 4)) {
            $pypi = "https://mirrors.aliyun.com/pypi/simple/"
        }
        Write-Output "UV_DEFAULT_INDEX=$pypi"
        Write-Output "UV_INDEX_URL=$pypi"
        Write-Output "PIP_INDEX_URL=$pypi"
    }
    Write-Output "MSA_NET_FALLBACK=1"
}
