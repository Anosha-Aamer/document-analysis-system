from fastapi import APIRouter, HTTPException
from app.rag_chain import get_qa_chain, get_langfuse_handler
from app.schemas import AskRequest, AskResponse, SourceChunk
from app.cache import redis_client
import json

router = APIRouter(prefix="/ask", tags=["QA"])

CACHE_TTL_SECONDS = 3600  # 1 hour


@router.post("", response_model=AskResponse)
def ask_question(request: AskRequest):
    cache_key = f"ask:{request.question.strip().lower()}"

    # 1. Pehle Redis mein check karo
    cached = redis_client.get(cache_key)
    if cached:
        return AskResponse(**json.loads(cached))

    # 2. Cache miss -> normal pipeline chalao
    try:
        chain = get_qa_chain()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load RAG chain: {str(e)}")

    try:
        handler = get_langfuse_handler()
        result = chain.invoke(request.question, config={"callbacks": [handler]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")

    sources = []
    for doc in result.get("context", []):
        sources.append(
            SourceChunk(
                document_id=doc.metadata.get("document_id"),
                section_index=doc.metadata.get("section_index"),
                title=doc.metadata.get("title"),
            )
        )

    response = AskResponse(answer=result["answer"], sources=sources)

    # 3. Result ko Redis mein save kar do agli baar ke liye
    redis_client.setex(cache_key, CACHE_TTL_SECONDS, response.model_dump_json())

    return response