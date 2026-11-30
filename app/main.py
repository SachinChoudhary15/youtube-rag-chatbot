

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import api_router
from app.vectorstore.qdrant_client import create_collection


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize required services during application startup."""

    create_collection()
    yield


app = FastAPI(
    title="YouTube RAG Chatbot",
    version="1.0.0",
    description=(
        "YouTube video transcript processing and "
        "retrieval-augmented generation chatbot."
    ),
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {"message": "Welcome to the YouTube RAG Chatbot API!"}


app.include_router(api_router)

