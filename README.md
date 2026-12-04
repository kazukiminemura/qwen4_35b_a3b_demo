# Qwen4-35B-A3B OpenVINO INT4 デモ

Windows上のブラウザーで、Qwen4-35B-A3Bと日本語でテキストチャットできます。Qwenの元チェックポイントからOpenVINO IRを生成し、言語モデルの重みをNNCFでINT4に圧縮します。TransformerはOpenVINOのIntel GPUプラグイン、N-gram埋め込みはOpenVINOのCPUプラグインで実行します。Optimum IntelのQwen4エクスポーターは埋め込み表にINT8を使用します。

[Qwenのモデルカード](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Optimum IntelのQwen4対応](https://github.com/huggingface/optimum-intel/pull/2173)

## 起動

変換済みモデル本体は約40.4 GBで、`models/Qwen4-35B-A3B-INT4-OV` にあります。以下を実行し、[ローカルチャット](http://127.0.0.1:8080/) を開きます。最初の応答ではGPUのコンパイルに時間がかかります。終了は `Ctrl+C` です。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1
```

## 変換

Windows x64、Python 3.12、`uv`、対応するIntel GPUを使用します。初回は約114 GBのチェックポイントと変換用の一時ファイルが必要です。空きディスク容量は約370 GBを目安にしてください。ダウンロード済みのチェックポイントは `-SourcePath` で指定できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\prepare-openvino.ps1
```

変換後、GPUとINT4モデルの生成を日本語の質問で確認します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Check
```

## チャットAPI

サーバー起動後、別の PowerShell で実行できます。コンテキスト長は2,048トークンです。

```powershell
$body = @{
    model = 'Qwen4-35B-A3B-INT4-OV'
    messages = @(@{ role = 'user'; content = '日本の首都を一言で答えてください。' })
    max_tokens = 32
} | ConvertTo-Json -Depth 4

$reply = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' `
    -Method Post -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply.choices[0].message.content
```
