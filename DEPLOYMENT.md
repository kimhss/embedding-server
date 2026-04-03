# 배포 & 운영 가이드

---

## 사전 준비

맥미니에서 **원격 로그인(SSH)** 이 활성화되어 있어야 한다.  
→ 시스템 설정 → 일반 → 공유 → **원격 로그인** ON

맥미니 터미널에서 접속 정보 확인:
```bash
ipconfig getifaddr en0   # IP 주소
whoami                   # username
```

---

## 1. 처음 배포

### 파일 전송

Windows Git Bash에서 실행. `USERNAME`, `MAC_IP` 를 본인 것으로 교체.

```bash
rsync -avz --exclude '.idea' --exclude '__pycache__' --exclude '*.pyc' \
  /c/Users/KIMHS/Desktop/embedding-server/ \
  USERNAME@MAC_IP:~/embedding-server/
```

### 맥미니 SSH 접속

```bash
ssh USERNAME@MAC_IP
```

### Python 환경 세팅

```bash
cd ~/embedding-server

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> BGE-M3 모델 (~2.5GB) 첫 실행 시 자동 다운로드. 시간이 걸린다.

### 서버 실행

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### 동작 확인

```bash
curl http://MAC_IP:8001/health
```

정상이면:
```json
{"status":"ok","model":"BAAI/bge-m3","dimension":1024,"device":"mps"}
```

`"device": "mps"` 이면 GPU 사용 중.

---

## 2. 코드 수정

### 흐름

```
Windows에서 코드 수정
       │
       ▼
rsync로 맥미니에 전송 (변경 파일만)
       │
       ▼
맥미니 SSH에서 서버 재시작
```

### 파일 전송 (수정할 때마다)

```bash
rsync -avz --exclude '.idea' --exclude '__pycache__' --exclude '*.pyc' \
  /c/Users/KIMHS/Desktop/embedding-server/ \
  USERNAME@MAC_IP:~/embedding-server/
```

### 맥미니에서 서버 재시작

실행 중인 uvicorn을 `Ctrl+C`로 종료 후:

```bash
source .venv/bin/activate
PYTORCH_ENABLE_MPS_FALLBACK=1 uvicorn app.main:app --host 0.0.0.0 --port 8001
```

---

## 3. 백그라운드 상시 실행

터미널 닫아도 서버가 유지되도록 `launchd`에 등록한다.

### plist 파일 생성

`USERNAME` 과 절대 경로를 본인 것으로 교체 후 맥미니에서 실행:

```bash
cat > ~/Library/LaunchAgents/com.embedding-server.plist << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.embedding-server</string>

  <key>ProgramArguments</key>
  <array>
    <string>/Users/USERNAME/embedding-server/.venv/bin/uvicorn</string>
    <string>app.main:app</string>
    <string>--host</string>
    <string>0.0.0.0</string>
    <string>--port</string>
    <string>8001</string>
  </array>

  <key>WorkingDirectory</key>
  <string>/Users/USERNAME/embedding-server</string>

  <key>EnvironmentVariables</key>
  <dict>
    <key>PYTORCH_ENABLE_MPS_FALLBACK</key>
    <string>1</string>
  </dict>

  <key>RunAtLoad</key>
  <true/>

  <key>KeepAlive</key>
  <true/>

  <key>StandardOutPath</key>
  <string>/Users/USERNAME/embedding-server/server.log</string>

  <key>StandardErrorPath</key>
  <string>/Users/USERNAME/embedding-server/server.log</string>
</dict>
</plist>
EOF
```

### 등록 및 시작

```bash
launchctl load ~/Library/LaunchAgents/com.embedding-server.plist
```

### 상태 확인

```bash
launchctl list | grep embedding-server
```

### 로그 확인

```bash
tail -f ~/embedding-server/server.log
```

### 중지 / 재시작

```bash
# 중지
launchctl unload ~/Library/LaunchAgents/com.embedding-server.plist

# 재시작 (코드 수정 후)
launchctl unload ~/Library/LaunchAgents/com.embedding-server.plist
launchctl load   ~/Library/LaunchAgents/com.embedding-server.plist
```

---

## 4. 자주 쓰는 명령어 요약

| 작업 | 명령어 |
|---|---|
| 파일 전송 | `rsync -avz --exclude '.idea' --exclude '__pycache__' --exclude '*.pyc' /c/Users/KIMHS/Desktop/embedding-server/ USERNAME@MAC_IP:~/embedding-server/` |
| SSH 접속 | `ssh USERNAME@MAC_IP` |
| venv 활성화 | `source .venv/bin/activate` |
| 서버 실행 | `PYTORCH_ENABLE_MPS_FALLBACK=1 uvicorn app.main:app --host 0.0.0.0 --port 8001` |
| 서비스 재시작 | `launchctl unload ~/Library/LaunchAgents/com.embedding-server.plist && launchctl load ~/Library/LaunchAgents/com.embedding-server.plist` |
| 로그 확인 | `tail -f ~/embedding-server/server.log` |
| 헬스체크 | `curl http://MAC_IP:8001/health` |
