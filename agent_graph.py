import base64
import io
import json
import os
from typing import Dict, TypedDict

import torch
import torchvision.transforms as transforms
from langgraph.graph import END, StateGraph
from PIL import Image
from dotenv import load_dotenv

from model import MultiLabelCOCONet

load_dotenv()

DEFAULT_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
]


class AgentState(TypedDict):
    image: Image.Image
    cnn_predictions: Dict[str, float]
    multimodal_llm_response: str
    final_description: str


def _load_classes() -> list[str]:
    path = "coco_classes.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list) and all(isinstance(x, str) for x in data) and data:
            return data
    return DEFAULT_CLASSES.copy()


def _infer_num_classes_from_checkpoint(checkpoint_path: str) -> int | None:
    try:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if "fc.weight" in state_dict:
            return int(state_dict["fc.weight"].shape[0])
    except Exception:
        return None
    return None


all_classes = _load_classes()
checkpoint_path = "coco_model.pth"
if os.path.exists(checkpoint_path):
    ckpt_classes = _infer_num_classes_from_checkpoint(checkpoint_path)
    if ckpt_classes and ckpt_classes != len(all_classes):
        all_classes = [f"class_{i}" for i in range(ckpt_classes)]

model = MultiLabelCOCONet(len(all_classes))
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


def predict_image(image: Image.Image, top_k: int = 5) -> Dict[str, float]:
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)[0]
    probs = outputs.detach().cpu().numpy().tolist()
    pairs = list(zip(all_classes, probs))
    pairs.sort(key=lambda item: item[1], reverse=True)
    top_pairs = pairs[: max(1, min(top_k, len(pairs)))]
    return {label: round(float(score), 4) for label, score in top_pairs}


def cnn_node(state: AgentState) -> AgentState:
    state["cnn_predictions"] = predict_image(state["image"], top_k=5)
    return state


def _call_openai_multimodal(image: Image.Image, preds: Dict[str, float]) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("OPENAI_MULTIMODAL_MODEL", "gpt-4o-mini")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError("OpenAI SDK is unavailable. Install `openai`.") from exc

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    preds_text = ", ".join([f"{k}:{v:.2f}" for k, v in preds.items()])
    prompt = (
        "You are validating and enhancing CNN multi-label predictions for a scene image. "
        "Given predictions and the image, provide one concise scene description and mention "
        "whether predictions look accurate."
    )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"CNN predictions: {preds_text}"},
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image_b64}"},
                ],
            }
        ],
    )
    text = getattr(response, "output_text", "").strip()
    return text or "Multimodal model returned an empty response."


def multimodal_llm_node(state: AgentState) -> AgentState:
    preds = state["cnn_predictions"]
    try:
        state["multimodal_llm_response"] = _call_openai_multimodal(state["image"], preds)
    except Exception:
        labels = ", ".join([f"{k}({v:.2f})" for k, v in preds.items()])
        state["multimodal_llm_response"] = (
            "Multimodal API unavailable; fallback summary from CNN predictions: "
            f"{labels}."
        )
    return state


def description_node(state: AgentState) -> AgentState:
    preds_text = ", ".join([f"{k}({v:.2%})" for k, v in state["cnn_predictions"].items()])
    state["final_description"] = (
        f"CNN detected {preds_text}. {state['multimodal_llm_response']}"
    )
    return state


graph = StateGraph(AgentState)

graph.add_node("cnn_node", cnn_node)
graph.add_node("multimodal_llm_node", multimodal_llm_node)
graph.add_node("description_node", description_node)

graph.set_entry_point("cnn_node")
graph.add_edge("cnn_node", "multimodal_llm_node")
graph.add_edge("multimodal_llm_node", "description_node")
graph.add_edge("description_node", END)

app_graph = graph.compile()