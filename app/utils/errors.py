from fastapi import HTTPException


class PreloadCacheConflict(HTTPException):
    def __init__(self, msg: str):
        msg = msg
        super.__init__(status_code=400, detail=msg)


class ModelNotFound(HTTPException):
    def __init__(self, model_name: str):
        msg = f"Model {model_name} not found!"
        super.__init__(status_code=400, detail=msg)
