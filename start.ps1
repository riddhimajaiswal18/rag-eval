param(
    [ValidateRange(0, 2147483647)]
    [int]$Limit = 0,
    [switch]$Force,
    [switch]$SkipDownload,
    [switch]$DownloadOnly,
    [ValidateSet('grobid', 'extracted-text')]
    [string]$ArxivSource = 'grobid',
    [ValidateRange(0, 2147483647)]
    [int]$BatchSize = 0,
    [switch]$WithVisual,
    [switch]$EvaluateRetrieval,
    [switch]$EvaluateOnly,
    [switch]$Serve
)

$ErrorActionPreference = 'Stop'

if ($SkipDownload -and $DownloadOnly) {
    throw 'Use either -SkipDownload or -DownloadOnly, not both.'
}
if ($Force -and $DownloadOnly) {
    throw '-Force refreshes extracted text and chunk artifacts; it cannot be used with -DownloadOnly.'
}
if ($EvaluateOnly -and $EvaluateRetrieval) {
    throw 'Use -EvaluateOnly to evaluate the existing index, or -EvaluateRetrieval to evaluate after ingestion, not both.'
}
if ($EvaluateOnly -and ($SkipDownload -or $DownloadOnly -or $Force -or $WithVisual -or $Limit -gt 0 -or $BatchSize -gt 0)) {
    throw '-EvaluateOnly cannot be combined with ingestion options.'
}
if ($EvaluateRetrieval -and $DownloadOnly) {
    throw '-EvaluateRetrieval cannot be combined with -DownloadOnly because no index update would occur.'
}
if ($Serve -and ($EvaluateRetrieval -or $EvaluateOnly -or $SkipDownload -or $DownloadOnly -or $Force -or $WithVisual -or $Limit -gt 0 -or $BatchSize -gt 0)) {
    throw '-Serve starts the persistent RAG server only and cannot be combined with ingestion or evaluation options.'
}

$projectRoot = $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$pdfDir = Join-Path $projectRoot 'download_corpus\rag_corpus\pdfs'
$chunkDir = Join-Path $projectRoot 'preprocessing\data\chunks'

if (-not (Test-Path $python)) {
    throw "Project Python environment not found at $python. Create it with uv sync before running the pipeline."
}

$needsQdrant = -not $DownloadOnly
if ($needsQdrant) {
    $missingSettings = @('QDRANT_URL', 'QDRANT_API_KEY') | Where-Object {
        [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($_, 'Process'))
    }
    if ($missingSettings.Count -gt 0) {
        throw "Set the required process environment variables before starting: $($missingSettings -join ', '). .env files are not loaded automatically."
    }
    $env:QDRANT_URL = $env:QDRANT_URL.Trim()
    $env:QDRANT_API_KEY = $env:QDRANT_API_KEY.Trim()
    if ([string]::IsNullOrWhiteSpace($env:QDRANT_COLLECTION)) {
        $env:QDRANT_COLLECTION = 'qwen3_embeddings'
    }
}

function Invoke-PipelineScript {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RelativePath,
        [string[]]$ScriptArguments = @()
    )

    $scriptPath = Join-Path $projectRoot $RelativePath
    Push-Location $projectRoot
    try {
        & $python $scriptPath @ScriptArguments
        if ($LASTEXITCODE -ne 0) {
            throw "$RelativePath failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

function Invoke-RetrievalEvaluation {
    Write-Host 'Running the active v3 retrieval evaluation: RAG@10, ColPali@5, RRF@10.'
    Write-Host 'Hybrid candidate sweep: BM25 20 + dense 5; BM25 5 + dense 5; BM25 5 + dense 10.'
    Invoke-PipelineScript 'evals\evaluate_multimodal_retrieval.py' -ScriptArguments @(
        'evals\datasets\golden_single_paper_v3.jsonl',
        'evals\datasets\golden_cross_paper_v3.jsonl',
        '--text-k', '10',
        '--visual-k', '5',
        '--fusion-k', '10',
        '--output', 'evals\reports\multimodal_retrieval_comparison_v3.json'
    )
}

if ($EvaluateOnly) {
    Invoke-RetrievalEvaluation
    return
}
if ($Serve) {
    Write-Host 'Starting the persistent RAG server; keep this PowerShell window open.'
    Invoke-PipelineScript 'scripts\rag_server.py'
    return
}

Write-Host 'Step 1/4: Downloading PDFs and extracting text...'
$downloadArguments = @()
if ($Limit -gt 0) { $downloadArguments += @('--limit', "$Limit") }
if ($Force) { $downloadArguments += '--force' }
if ($SkipDownload) { $downloadArguments += '--skip-download' }
if ($DownloadOnly) { $downloadArguments += '--download-only' }
Invoke-PipelineScript 'download_corpus\download_pdfs.py' -ScriptArguments $downloadArguments
if ($DownloadOnly) {
    Write-Host 'PDF download finished. Text extraction, chunking, embedding, and indexing were skipped.'
    return
}

Write-Host 'Step 2/4: Chunking the corpus (GROBID is needed only when TEI files are missing)...'
$chunkArguments = @('--source', $ArxivSource)
if ($Force -and $ArxivSource -eq 'grobid') { $chunkArguments += '--overwrite' }
Invoke-PipelineScript 'preprocessing\chunking.py' -ScriptArguments $chunkArguments

$pdfIds = @(
    Get-ChildItem -LiteralPath $pdfDir -Filter '*.pdf' -File -ErrorAction SilentlyContinue |
        ForEach-Object { $_.BaseName }
)
$chunkFiles = @(Get-ChildItem -LiteralPath $chunkDir -Filter '*_chunks.json' -File -ErrorAction SilentlyContinue)
$expectedIds = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($id in $pdfIds) { [void]$expectedIds.Add($id) }
$actualIds = @($chunkFiles | ForEach-Object { $_.BaseName -replace '_chunks$', '' })
$unexpectedIds = @($actualIds | Where-Object { -not $expectedIds.Contains($_) })
$missingIds = @($pdfIds | Where-Object { $_ -notin $actualIds })
if ($pdfIds.Count -eq 0 -or $unexpectedIds.Count -gt 0 -or $missingIds.Count -gt 0) {
    throw "Chunk files must match the downloaded PDF corpus. Missing: $($missingIds -join ', '); unexpected: $($unexpectedIds -join ', ')."
}

Write-Host "Step 3/4: Generating or resuming Qwen embeddings for $($pdfIds.Count) papers..."
$embeddingArguments = @()
if ($BatchSize -gt 0) { $embeddingArguments += @('--batch-size', "$BatchSize") }
Invoke-PipelineScript 'preprocessing\embeddings.py' -ScriptArguments $embeddingArguments

Write-Host 'Step 4/4: Validating the embedding cache and ingesting it into Qdrant...'
Invoke-PipelineScript 'retrieval\qdrant_setup.py'

if ($EvaluateRetrieval) {
    Write-Host 'Ingestion finished; starting retrieval evaluation...'
    Invoke-RetrievalEvaluation
}

if ($WithVisual) {
    Write-Host 'Step 5/6: Detecting and cropping visual regions...'
    Invoke-PipelineScript 'scripts\extract_visual_regions.py'

    Write-Host 'Step 6/6: Embedding and indexing visual regions...'
    Invoke-PipelineScript 'scripts\index_visual_regions.py'
}

Write-Host 'Corpus ingestion finished.'
Write-Host 'Text retrieval: .\.venv\Scripts\python.exe scripts\query.py'
Write-Host 'Streamed text RAG answer: .\.venv\Scripts\python.exe scripts\rag_query.py "your question" --mode text --text-mode hybrid --text-top-k 30'
