A simple cli tool that takes input images and determines the probability of it being AI generated.

#### Install and usage
```bash
# clone
git pull https://github.com/KainTaimu/ai_illust_detector.git
cd ai_illust_detector

# install dependencies
uv sync

# run help
uv run ai_illust_detector --help

# run as CLI tool on local files
uv run ai_illust_detector TEST.png

# run as server
uv run ai_illust_detector --server --host 127.0.0.1 --port 8080
```

#### Server API
Endpoint is `/detect` and expects JSON with base64 encoded image
```jsonc
{
  "images": [
    // with filename
    {
      "filename": "test.jpg",
      "data": "Njc2NzY3Njc2Nw=="
    },
    // or without filename
    "c3Vic2NyaWJlIHRvIGhvc2hpbWFjaGkgc3Vpc2Vp"
  ]
}
```
and responds with
```jsonc
{
  "results": [
    // with filename
    {
      "filename": "test.jpg",
      "real_score": 0.10530328005552292,
      "ai_score": 0.8946967720985413
    },
    // without filename
    {
      "real_score": 0.5943266749382019,
      "ai_score": 0.4056733250617981
    }
  ]
}
```
