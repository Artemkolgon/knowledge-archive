import os, sqlite3, hashlib, uuid, json
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(os.getenv('ARCHIVE_DATA', './data')).resolve()
FILES = ROOT / 'files'; FILES.mkdir(parents=True, exist_ok=True)
DB = ROOT / 'archive.sqlite3'
app = FastAPI(title='Архив знаний', description='Учебный прототип цифрового архива')

def connection():
    con=sqlite3.connect(DB); con.row_factory=sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON'); return con
with connection() as db:
    db.executescript('''CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,document_id TEXT NOT NULL REFERENCES documents(id),version_number INTEGER NOT NULL,original_name TEXT NOT NULL,file_path TEXT NOT NULL,sha256 TEXT NOT NULL,file_size INTEGER NOT NULL,created_at TEXT NOT NULL,index_status TEXT NOT NULL, UNIQUE(document_id,version_number));
    CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY,version_id TEXT NOT NULL REFERENCES versions(id),chunk_index INTEGER NOT NULL,text TEXT NOT NULL, UNIQUE(version_id,chunk_index));''')

def now(): return datetime.now(timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def extract(path, suffix):
    if suffix in ('.txt','.md'): return path.read_text(encoding='utf-8-sig')
    if suffix=='.pdf':
        from pypdf import PdfReader
        return '\n'.join(p.extract_text() or '' for p in PdfReader(str(path)).pages)
    if suffix=='.docx':
        from docx import Document
        return '\n'.join(p.text for p in Document(str(path)).paragraphs)
    raise ValueError('Поддерживаются TXT, MD, PDF, DOCX')
def get_store():
    import chromadb
    from sentence_transformers import SentenceTransformer
    if not hasattr(get_store,'store'):
        model=SentenceTransformer(os.getenv('EMBEDDING_MODEL','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'))
        client=chromadb.PersistentClient(path=str(ROOT / 'chroma'))
        collection=client.get_or_create_collection(name='knowledge_chunks',metadata={'hnsw:space':'cosine'})
        get_store.store=(model,collection)
    return get_store.store

def index_version(vid, did, content):
    if not content.strip(): return 'no_text'
    pieces=[content[i:i+500] for i in range(0,len(content),450) if content[i:i+500].strip()]
    model,coll=get_store(); ids=[str(uuid.uuid4()) for _ in pieces]
    vectors=model.encode(pieces,normalize_embeddings=True).tolist()
    coll.add(ids=ids,embeddings=vectors,documents=pieces,metadatas=[{'document_id':did,'version_id':vid,'chunk_index':i} for i in range(len(pieces))])
    try:
        with connection() as db:
            db.executemany('INSERT INTO chunks VALUES(?,?,?,?)',[(key,vid,i,t) for i,(key,t) in enumerate(zip(ids,pieces))])
    except Exception:
        coll.delete(ids=ids); raise
    return 'indexed'

async def save_file(file, document_id=None):
    original=Path(file.filename or '').name; suffix=Path(original).suffix.lower()
    if suffix not in ('.txt','.md','.pdf','.docx'): raise HTTPException(400,'Поддерживаются файлы TXT, MD, PDF и DOCX')
    vid=str(uuid.uuid4()); path=FILES/(vid+suffix); size=0
    try:
        with path.open('wb') as out:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>20*1024*1024: raise HTTPException(413,'Максимальный размер файла — 20 МБ')
                out.write(chunk)
        if not size: raise HTTPException(400,'Пустой файл')
        try: content=extract(path,suffix)
        except Exception as e: raise HTTPException(400, 'Не удалось прочитать файл: '+str(e))
        checksum=digest(path); t=now(); newdoc=document_id is None; did=document_id or str(uuid.uuid4())
        with connection() as db:
            db.execute('BEGIN IMMEDIATE')
            if newdoc: db.execute('INSERT INTO documents VALUES(?,?,?,?)',(did,original,t,t))
            elif not db.execute('SELECT 1 FROM documents WHERE id=?',(did,)).fetchone(): raise HTTPException(404,'Документ не найден')
            prev=db.execute('SELECT version_number,sha256 FROM versions WHERE document_id=? ORDER BY version_number DESC LIMIT 1',(did,)).fetchone()
            if prev and prev['sha256']==checksum: raise HTTPException(409,'Содержимое совпадает с последней версией')
            number=prev['version_number']+1 if prev else 1
            db.execute('INSERT INTO versions VALUES(?,?,?,?,?,?,?,?,?)',(vid,did,number,original,str(path),checksum,size,t,'pending'))
            db.execute('UPDATE documents SET updated_at=? WHERE id=?',(t,did))
        # File and metadata remain available if semantic indexing fails.
        try: status=index_version(vid,did,content); error=None
        except Exception as e: status='failed'; error=str(e)
        with connection() as db: db.execute('UPDATE versions SET index_status=? WHERE id=?',(status,vid))
        return {'document_id':did,'version_id':vid,'version_number':number,'sha256':checksum,'index_status':status,'index_error':error}
    except Exception:
        with connection() as db: exists=db.execute('SELECT 1 FROM versions WHERE id=?',(vid,)).fetchone()
        if not exists: path.unlink(missing_ok=True)
        raise
    finally: await file.close()

@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/documents')
async def create_document(file:UploadFile=File(...)): return await save_file(file)
@app.post('/documents/{document_id}/versions')
async def create_version(document_id:str,file:UploadFile=File(...)): return await save_file(file,document_id)
@app.get('/documents')
def documents():
    with connection() as db: return [dict(x) for x in db.execute('SELECT * FROM documents ORDER BY created_at DESC')]
@app.get('/documents/{document_id}')
def document(document_id:str):
    with connection() as db:
        row=db.execute('SELECT * FROM documents WHERE id=?',(document_id,)).fetchone()
        if not row: raise HTTPException(404,'Документ не найден')
        versions=[dict(x) for x in db.execute('SELECT * FROM versions WHERE document_id=? ORDER BY version_number',(document_id,))]
        for v in versions: v.pop('file_path',None)
        return {**dict(row),'versions':versions}
def get_version(document_id,version_id):
    with connection() as db: row=db.execute('SELECT * FROM versions WHERE id=? AND document_id=?',(version_id,document_id)).fetchone()
    if not row: raise HTTPException(404,'Версия не найдена')
    return dict(row)
@app.get('/documents/{document_id}/versions/{version_id}')
def version(document_id:str,version_id:str):
    row=get_version(document_id,version_id); row.pop('file_path'); return row
@app.post('/documents/{document_id}/versions/{version_id}/verify')
def verify(document_id:str,version_id:str):
    v=get_version(document_id,version_id)
    try: current=digest(Path(v['file_path']))
    except FileNotFoundError: return {'status':'missing','expected_sha256':v['sha256']}
    except OSError as e: raise HTTPException(500,'Ошибка чтения: '+str(e))
    return {'status':'match' if current==v['sha256'] else 'mismatch','expected_sha256':v['sha256'],'actual_sha256':current}
@app.get('/documents/{document_id}/versions/{version_id}/file')
def download(document_id:str,version_id:str):
    v=get_version(document_id,version_id); path=Path(v['file_path'])
    if not path.exists(): raise HTTPException(404,'Файл отсутствует')
    return FileResponse(path,filename=v['original_name'])
class SearchRequest(BaseModel):
    query:str=Field(min_length=1,max_length=2000)
    top_k:int=Field(default=5,ge=1,le=50)
@app.post('/search')
def search(req:SearchRequest):
    try:
        model,coll=get_store()
        if not coll.count(): return {'results':[]}
        found=coll.query(query_embeddings=model.encode([req.query],normalize_embeddings=True).tolist(),n_results=min(req.top_k,coll.count()),include=['documents','metadatas','distances'])
        return {'distance':'cosine distance (меньше — ближе)','results':[{'text':t,'metadata':m,'distance':d} for t,m,d in zip(found['documents'][0],found['metadatas'][0],found['distances'][0])]}
    except Exception as e: raise HTTPException(503,'Поиск недоступен: '+str(e))
@app.get('/export/metadata')
def export():
    with connection() as db:
        docs=[dict(r) for r in db.execute('SELECT * FROM documents')]
        versions=[dict(r) for r in db.execute('SELECT id,document_id,version_number,original_name,sha256,file_size,created_at,index_status FROM versions')]
    return {'documents':docs,'versions':versions}
