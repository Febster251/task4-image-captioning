from pydantic import BaseModel


class CaptionResponse(BaseModel):
    """Response returned by the /caption endpoint."""
    caption: str