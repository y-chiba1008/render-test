import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from faster_whisper import WhisperModel

logger = logging.getLogger('uvicorn')

# 環境変数読み込み
load_dotenv(verbose=True)
model_name = os.getenv('MODEL_NAME', 'tiny')
enable_docs = os.getenv('ENABLE_DOCS', 'false')
enable_docs = enable_docs.strip().lower() == 'true'

# アプリケーション初期化
app = FastAPI(
    docs_url= '/docs' if enable_docs else None,
    redoc_url= '/redoc' if enable_docs else None,
    openapi_url= '/openapi.json' if enable_docs else None,
)

# モデル初期化
logger.info(f'start setup [model_name={model_name}]')
model = WhisperModel(model_name, device='cpu', compute_type='int8')
logger.info('finish setup')

@app.post('/')
def transcript(audio: UploadFile = File(...)):
    logger.info('start transcript')

    # バリデーション
    if audio.content_type not in ['audio/wav']:
        raise HTTPException(status_code=400, detail='対応していないファイル形式です。')

    # 推論実行
    segments, info = model.transcribe(audio.file, beam_size=5)

    # レスポンス整形
    result = ''
    for segment in segments:
        logger.info('[%.2fs -> %.2fs] %s' % (segment.start, segment.end, segment.text))
        result += segment.text
    
    return {'result': result}
