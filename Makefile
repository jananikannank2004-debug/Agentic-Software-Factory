.PHONY: install run test demo lint clean

install:
	python -m pip install -r requirements.txt

run:
	python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

test:
	python -m pytest tests/ -v --timeout=30 --tb=short

demo:
	python scripts/run_demo.py --idea "a CLI todo app in Python"

lint:
	python -m py_compile app/main.py

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('workspaces').iterdir() if p.is_dir()]"
