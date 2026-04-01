# Enhanced COCO Multi-Label Visual Agent API

End-to-end pipeline:

- FastAPI image upload endpoint
- COCO multi-label CNN inference
- LangGraph 3-node workflow
- Multimodal LLM enhancement
- Structured JSON response

## Project Structure

- `model.py`: `MultiLabelCOCONet` architecture (3 conv blocks + GAP + sigmoid)
- `agent_graph.py`: LangGraph (`cnn_node -> multimodal_llm_node -> description_node`)
- `app.py`: FastAPI endpoint `POST /enhanced-vision`
- `test_api.ipynb`: Training/demo/testing notebook
- `coco_classes.json`: Class names used at inference
- `coco_model.pth`: Trained model weights
- `train_results.png`: Training loss curve image

## 1) Setup

```bash
pip install -r requirements.txt
```

Optional `.env` setup (recommended):

```bash
copy .env.example .env
```

Then edit `.env` and paste your real key.

Optional env var for real multimodal enhancement:

```bash
set OPENAI_API_KEY=your_key_here
```

PowerShell (current terminal session):

```powershell
$env:OPENAI_API_KEY="your_key_here"
```

Where to place it:

- Set it in the same terminal session before running `uvicorn`.
- The code reads it from environment variable `OPENAI_API_KEY` in `agent_graph.py`.
- You can also place it in `.env` (auto-loaded via `python-dotenv`).
- Do not hardcode the key in `app.py` or `agent_graph.py`.

Optional model override:

```bash
set OPENAI_MULTIMODAL_MODEL=gpt-4o-mini
```

## 2) Train CNN (Colab/Kaggle)

Use `test_api.ipynb` for training flow.

Dataset command (Colab/Kaggle):

```bash
!kaggle datasets download -d shubham2703/coco-dataset-for-multi-label-image-classification
```

Training requirements to satisfy task:

- Multi-label outputs with sigmoid
- BCE loss (`nn.BCELoss`)
- Reasonable loss convergence
- Save `coco_model.pth`
- Save curve image as `train_results.png`

After training, copy `coco_model.pth` into this project root.

## 3) Keep Class Names In Sync

Update `coco_classes.json` with the exact class list used during training, in the same order as label indices.

Example:

```json
["person", "book", "chair"]
```

## 4) Run API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## 5) Test Endpoint

```bash
curl -X POST "http://localhost:8000/enhanced-vision" -F "file=@test_image.jpg"
```

Expected JSON format:

```json
{
  "cnn_predictions": {"person": 0.92, "book": 0.78, "chair": 0.65},
  "multimodal_enhancement": "Multiple people reading books at tables. CNN predictions accurate for classroom setting.",
  "final_enhanced_response": "CNN detected person(92%), book(78%), chair(65%). Multimodal LLM confirms classroom study scene."
}
```

## 6) Submission Checklist

Before zipping, confirm these exist and run:

- `model.py`
- `agent_graph.py`
- `app.py`
- `requirements.txt`
- `test_api.ipynb`
- `train_results.png`
- `coco_model.pth`
- `coco_classes.json`

Then zip the folder and submit.
