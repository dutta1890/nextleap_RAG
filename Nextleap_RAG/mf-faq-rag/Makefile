.PHONY: scrape load chunk embed index eval ui clean

SCRAPE := python src/ingest.py
LOAD   := python src/load.py
CHUNK  := python src/chunk.py
EMBED  := python src/embed.py
INDEX  := python src/index.py
EVAL   := python eval/run_eval.py
UI     := streamlit run app.py

scrape:
	$(SCRAPE)

load:
	$(LOAD)

chunk:
	$(CHUNK)

embed:
	$(EMBED)

index:
	$(INDEX)

eval:
	$(EVAL)

eval-quick:
	$(EVAL) --quick

ui:
	$(UI)

clean:
	rm -rf data/raw/* data/chunks.jsonl data/embeddings.npy data/chroma data/traces data/documents.jsonl
