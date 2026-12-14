"""SAÜ Proje 4 — yerel PDF indeksleme ve kaynaklı soru-cevap."""

import hashlib
import json
import re
import os
import uuid
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "calisma"
EMBED = "qwen3-embedding:0.6b"
LLM = "llama3.2:3b"
SIZE, OVERLAP = 1100, 180


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def api(endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(
        "http://127.0.0.1:11434/api/" + endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
            return json.load(response)
    except URLError as e:
        detail = e.read().decode(errors="replace") if hasattr(e, "read") else str(e)
        raise RuntimeError(f"Ollama {endpoint} çağrısı başarısız. {detail}") from e


def embed(texts):
    vectors = api("embed", {"model": EMBED, "input": texts, "truncate": False})[
        "embeddings"
    ]
    if len(vectors) != len(texts) or any(not vector for vector in vectors):
        raise ValueError("Ollama eksik vektör döndürdü.")
    return vectors


def build(pdf, log=print):
    import chromadb
    from filelock import FileLock

    DATA.mkdir(exist_ok=True)
    with FileLock(str(DATA / "indeks.lock"), timeout=600):
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        models = {m["name"]: m["digest"] for m in api("tags")["models"]}
        for name in (EMBED, LLM):
            if name not in models:
                raise RuntimeError(
                    "Eksik model. Terminalde çalıştır: ollama pull " + name
                )
        config = [
            digest, pdf.name,
            models[EMBED],
            SIZE,
            OVERLAP,
            version("docling"),
            version("langchain-text-splitters"),
            "native-page-article-v2",
        ]
        key = hashlib.sha256(json.dumps(config).encode()).hexdigest()
        db = chromadb.PersistentClient(path=str(DATA / "chroma"))
        state = DATA / "indeks.json"
        if state.exists():
            old = json.loads(state.read_text(encoding="utf-8"))
            available = {c.name for c in db.list_collections()}
            markdown = DATA / old["collection"] / "yonetmelik.md"
            if (
                old["key"] == key
                and markdown.is_file()
                and old["collection"] in available
            ):
                collection = db.get_collection(
                    old["collection"], embedding_function=None
                )
                if collection.count() == old["chunks"]:
                    return collection, old
        from docling.datamodel.base_models import ConversionStatus, InputFormat
        from docling.document_converter import DocumentConverter, NativePdfFormatOption
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        log("Docling yönetmeliğin metin katmanını sayfa sayfa Markdown’a dönüştürüyor.")
        converter = DocumentConverter(
            format_options={InputFormat.PDF: NativePdfFormatOption()}
        )
        result = converter.convert(pdf)
        if result.status != ConversionStatus.SUCCESS:
            raise ValueError(f"Docling dönüşümü tamamlayamadı: {result.status}")
        doc = result.document
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=SIZE, chunk_overlap=OVERLAP
        )
        chunks, pages = [], []
        article = "Belirtilmemiş"
        for page in sorted(doc.pages):
            md = doc.export_to_markdown(page_no=page).strip()
            pages.append(f"<!-- PDF sayfası {page} -->\n{md}")
            heading = r"(?im)^(?=[#* \t]*(?:(?:GEÇİCİ|EK)\s+)?MADDE[ \t]+\d+)"
            for section in re.split(heading, md):
                match = re.match(r"(?i)[#* \t]*((?:(?:GEÇİCİ|EK)\s+)?MADDE[ \t]+\d+(?:/[A-Za-z])?)", section)
                if match:
                    article = match.group(1)
                for part in splitter.split_text(section):
                    chunks.append((page, article, part))
        if not chunks:
            raise ValueError(
                "PDF’den metin çıkarılamadı. Metin tabanlı yönetmelik PDF’sini kullan."
            )
        log(f"LangChain RecursiveCharacterTextSplitter: {len(chunks)} parça, hedef {SIZE} karakter, örtüşme {OVERLAP}.")
        name = "sau-" + uuid.uuid4().hex
        folder = DATA / name
        folder.mkdir()
        col = db.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )
        try:
            (folder / "yonetmelik.md").write_text("\n\n".join(pages), encoding="utf-8")
            for start in range(0, len(chunks), 12):
                batch = chunks[start : start + 12]
                docs = [t for _, _, t in batch]
                ids = [f"K{i + 1:04}" for i in range(start, start + len(batch))]
                log(f"Qwen3 → ChromaDB • {start + len(batch)}/{len(chunks)} parça")
                col.add(
                    ids=ids,
                    documents=docs,
                    embeddings=embed(docs),
                    metadatas=[{"page": p, "article": a, "file": pdf.name} for p, a, _ in batch],
                )
            if col.count() != len(chunks):
                raise ValueError("Vektör sayısı ile parça sayısı uyuşmuyor.")
            info = {
                "key": key,
                "collection": name,
                "pages": len(pages),
                "chunks": len(chunks),
                "pdf_sha256": digest,
                "embedding": EMBED,
                "llm": LLM,
            }
            save_json(state, info)
        except Exception:
            db.delete_collection(name)
            raise
        return col, info


def retrieve(collection, question):
    query = question.strip()
    if not 1 <= len(query) <= 1200:
        raise ValueError("1–1200 karakterlik bir soru gir.")
    prompt = (
        "Instruct: Retrieve passages from the supplied document that answer the question.\nQuery: "
        + query
    )
    vector = embed([prompt])[0]
    print(f"Soru vektörü ({EMBED}): {len(vector)} boyut, ilk 5 değer: {vector[:5]}")
    hits = collection.query(
        query_embeddings=[vector],
        n_results=min(5, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    sources = [
        {"id": i, "page": m["page"], "article": m["article"], "text": d, "score": 1 - s}
        for i, m, d, s in zip(
            hits["ids"][0],
            hits["metadatas"][0],
            hits["documents"][0],
            hits["distances"][0],
        )
    ]
    return sources


def answer(query, sources):
    passages = "\n\n".join(
        f"[{s['id']}] PDF s. {s['page']} | {s['article']}\n{s['text']}" for s in sources
    )
    response = api(
        "chat",
        {
            "model": LLM,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 384},
            "messages": [
                {
                    "role": "system",
                    "content": "Soruyu Türkçe yanıtla. Yalnızca verilen alıntıları bilgi kaynağı olarak kullan. Alıntılar cevap için yetersizse yalnızca 'Bilmiyorum.' de. Maddeleri, sayıları ve istisnaları uydurma. En ilgili maddeye dayanarak kısa ve tam cümlelerle cevap ver.",
                },
                {"role": "user", "content": f"Alıntılar:\n{passages}\n\nSoru: {query}"},
            ],
        },
    )
    answer = response["message"]["content"].strip()
    if not answer:
        raise ValueError("Llama boş cevap döndürdü. Yeniden dene.")
    return answer

def select_pdf():
    default = next(ROOT.glob("SAU-*.pdf"), ROOT / "SAU-EğitimÖğretimYönetmeliği.pdf")
    while True:
        raw = input(f"PDF yolu (Enter: {default}): ").strip().strip('"').strip("'")
        pdf = Path(raw).expanduser() if raw else default
        if pdf.is_file() and pdf.suffix.lower() == ".pdf":
            return pdf
        print("PDF bulunamadı. Dosyanın yolunu tekrar girin.")


def inspect_record(collection, key, scores):
    record = collection.get(ids=[key], include=["documents", "metadatas", "embeddings"])
    if not record["ids"]:
        print("Bu kimlikte kayıt bulunamadı.")
        return
    meta = record["metadatas"][0]
    print(f"{key} | {meta['file']} | PDF s. {meta['page']} | {meta['article']}")
    print(record["documents"][0])
    vector = record["embeddings"][0]
    print(f"Belge vektörü ({EMBED}): {len(vector)} boyut, ilk 5 değer: {vector[:5]}")
    if key in scores:
        print(f"Son soruyla kosinüs benzerliği: {scores[key]:.3f}")


def main():
    collection = None
    scores = {}
    print("RAG OFF | /rag on: PDF seç | /rag off: kaynakları kapat | /db K0001: parçayı göster | /cik")
    while True:
        question = input("\nSorunuz> ").strip()
        command = question.lower().lstrip("/")
        if not question:
            continue
        if command in ("cik", "çık"):
            return
        try:
            if command == "rag off":
                collection = None
                scores.clear()
                print("RAG OFF | Sorular Llama’ya kaynaksız gönderilecek.")
            elif command == "rag on":
                pdf = select_pdf()
                collection, info = build(pdf)
                scores.clear()
                print(f"RAG ON | {pdf.name} | {info['pages']} sayfa | {info['chunks']} parça")
                print("LangChain chunking, Qwen3 embedding ve ChromaDB hazır. Sorunuzu yazın.")
            elif command.partition(" ")[0] == "db" or re.fullmatch(r"k\d+", command):
                if collection is None:
                    print("RAG OFF | ChromaDB erişimi kapalı.")
                    continue
                parts = command.split()
                key = parts[-1].upper() if command != "db" else "K0001"
                inspect_record(collection, key, scores)
            else:
                hits = retrieve(collection, question) if collection is not None else []
                scores = {h["id"]: h["score"] for h in hits}
                for h in hits:
                    print(f"{h['id']} | PDF s. {h['page']} | {h['article']} | kosinüs {h['score']:.3f}")
                print(LLM, answer(question, hits), sep="\n")
        except (RuntimeError, ValueError, OSError) as error:
            print(error)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nOturum kapandı.")
