from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from agent_graph import app_graph

app = FastAPI()


@app.post("/enhanced-vision")
async def enhanced_vision(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        image = Image.open(file.file).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    state = {
        "image": image,
        "cnn_predictions": {},
        "multimodal_llm_response": "",
        "final_description": "",
    }

    result = app_graph.invoke(state)

    return {
        "cnn_predictions": result["cnn_predictions"],
        "multimodal_enhancement": result["multimodal_llm_response"],
        "final_enhanced_response": result["final_description"],
    }