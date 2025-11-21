# YOLOv11 as a Service
## You Only Look Once - YOLO

[YOLO](https://docs.ultralytics.com/) from (Ultralytics)[https://github.com/ultralytics] is one of the best real-time object detection and image segmentation model. It has unmatched performance in terms of speed and accuracy. Also it comes with a framework that allows you to do so much more.

## Containerization of YOLOv11

The main motivation for this project was to create a plug&play component for a modular data preprocessing framework.

To create such component ultralytics python package was wrapped with **FastAPI** and then containerized with **Docker**. This design has it's strengths and weaknesses.

### Strengths of this design

- Allows **quick and easy installation** on any machine,
- Enables integration of YOLOv11 into large systems **without the risk of having dependency conflicts**.
- Containerized pytorch applications have a **simplified memory management**.
- It has a built in model cache system, that allows you to reuse or preload YOLO models, for faster inference.

### Weaknesses of this design

- Can't send files or binary objects directly to YOLO model through FastAPI.
- Must use paths to specify sources, or models, which means you need to mount your dataset and model folders.
- Probably won't work well if deployed remotely (you would have to have at least the input data on the remote as well).

## Supported YOLOv11 Features

The main use-case of this project is to provide **YOLOv11 prediction capabilities**. In other words, this container exposes mainly the ***predict* mode**, which includes all the **tasks** (like ***detect***, ***segment***, ***classify***, ***pose***, ***obb***).

<table>
<tr><td>

| YOLO Mode             | Containerized Support |
|-----------------------|-----------------------|
| Train                 | ❌                    |
| Val                   | ❌                    |
| Predict <sup>*</sup>  | ✅                    |
| Export                | ❌                    |
| Track                 | ❌                    |
| Benchmark             | ❌                    |

</td>
<td>

| YOLO Task             | Containerized Support |
|-----------------------|-----------------------|
| Detect                | ✅                    |
| Segment               | ✅                    |
| Classify              | ✅                    |
| Pose                  | ✅                    |
| OBB                   | ✅                    |

</td></tr>
</table>

<sup>* The endpoint for the **predict** has built in thread safety.</sup>

However the ***predict*** mode, in this case, has some some constraints on the arguments that you can pass. Specifically this project supports the following source types: ***image paths***, ***video paths***, ***folder paths***, ***csv with paths*** (no urls!), and ***glob patterns***.

<table>
<tr>
<td>

| Source types                  | Containerized Support |
|-------------------------------|-----------------------|
| image path                    | ✅                    |
| image url                     | ✅                    |
| screenshot<sup>*</sup>        | ❌                    |
| PIL<sup>**</sup>              | ❌                    |
| OpenCV<sup>**</sup>           | ❌                    |
| numpy<sup>**</sup>            | ❌                    |
| torch<sup>**</sup>            | ❌                    |

</td>
<td>

| Source types                  | Containerized Support |
|-------------------------------|-----------------------|
| CSV (paths only)              | ✅                    |
| directory path                | ✅                    |
| glob                          | ✅                    |
| YouTube<sup>***</sup>         | ❌                    |
| stream<sup>***</sup>          | ❌                    |
| multi-stream<sup>***</sup>    | ❌                    |
| webcam<sup>*</sup>            | ❌                    |

</td>
</tr>
</table>
 
<sup>* These source options are impractical when running YOLO in container.</sup>  
<sup>** These source options are are hard to send with HTTP and can be substituted with a regular paths/globs.</sup>  
<sup>*** I wasn't able to reliably test these options, but I might add support for them later.</sup>


## Quickstart

Clone this repo on your host machine and go to the root folder.

```bash
git clone https://github.com/Angelonios/yolov11_predict_service
cd yolov11_predict_service/
```

### Docker compose

Here you can see how to use this container with docker compose.  

Copy the `.env_template` to `.env` and set the following env vars.

| Env var       | meaning                                   |
|---------------|-------------------------------------------|
| DATASET       | Folder containing inputs for inference    |
| OUTPUT_FOLDER | Folder for inference outputs              |
| MODELS_FOLDER | Folder containing models for inference    |
| CACHE_SIZE    | Maximum loaded models in memory           |
| PRELOAD       | Models to preload into memory on startup  |

Example values for the env vars:

```bash
DATASET=/path/to/my/dataset/folder
OUTPUT_FOLDER=/path/to/my/output/folder
MODELS_FOLDER=/path/to/my/models/folder
CACHE_SIZE=5
PRELOAD='yolo11x.pt, yolo11x-seg.pt'
```

*Note*: Take care to avoid preloading more models than you cache allows you. For example if you load 5 models with cache size 3, then you will get an error.  

Then run:

```bash
docker compose up
```

## Schemas

Since ultralytics package was wrapped with FastAPI, you can use the builtin OpenAPI docs at `http://localhost:your_port/docs`.  

Every field has also short description, so that you don't need to use the ultralytics docs all the time.

### Requests

The requests here mimic the ultralytics YOLO **model** and **predict** args as well as their default values.   

```python
class RequestArgs(BaseModel):
    model: ModelArgs | None = Field(ModelArgs(), description=Req.m_args)
    predict: PredictArgs | None = Field(PredictArgs(), description=Req.p_args)
```

Ultralytics package has `model`, `task`, `verbose`. Here `task` was omitted, because the ultralytics package can guess the task from the model.  

So there are only two **model** args: `model_name` and `verbose`.

```python
class ModelArgs(BaseModel):
    model_name: str | None = Field("yolo11n.pt", description=Model.model)
    verbose: bool | None = Field(False, description=Model.verbose)
```

*Note*: You should pass the ***filenames*** of your models in your `MODELS_FOLDER`, and avoid using *relative* or *absolute paths*! 

Most of the **predict** args from Ultralytics package are supported, with exception of visualization arg `show`.

```python
class PredictArgs(BaseModel):
    source: str | None = Field("ultralytics/assets", description=Pred.source)
    conf: float | None = Field(0.25, description=Pred.conf)
    ...
```

### Results

In Ultralytics package **predict** returns a object from class `ultralytics.engine.results.Results`, which holds many values in the GPU memory.  
The FastAPI wrapper then moves all of the values into CPU memory and returns it in a similar format, as you can see below.

```python
class Result(BaseModel):
    orig_shape: tuple[int, int] = Field(description=Results.orig_shape)
    boxes: Boxes | None = Field(description=Results.boxes)
    masks: Masks | None = Field(description=Results.masks)
    probs: Probs | None = Field(description=Results.probs)
    keypoints: Keypoints | None = Field(description=Results.keypoints)
    obb: OBB | None = Field(description=Results.obb)
    speed: dict[str, float] = Field(description=Results.speed)
    names: dict[int, str] = Field(description=Results.names)
    path: str = Field(description=Results.path)
    save_dir: str | None = Field(description=Results.save_dir)
```

The nested results objects like, `Boxes`, `Masks`, etc. are missing fields `orig_shape`, `is_track`, `id`.  
The `orig_shape` field is already present in the parent result object, and I have not identified a reason to keep it also in the nested result objects (please let me know, if I missed something).  
Fields `is_track` and `id` were removed from result object since these are related to the ***track*** mode, which is not supported.  

`Masks` are additionally missing the `data` field. It contains the inference time binary mask, which is low resolution and also very heavy for serialization. To extract high resolution masks from inference results, one can use for example the `xy` attribute as it is mentioned in the 4. step of this [guide](https://docs.ultralytics.com/guides/isolating-segmentation-objects/#recipe-walkthrough).

## Testing

Basic tests of the whole container are included in the `tests/` folder. Below you can see the basic "client" code that can be used to call the **predict** endpoint.

```python
def post(model=None, source=None, stream=False, verbose=False, kwargs={}, port=8080, timeout=None):
    payload = {
        "model": {
            "model_name": model,
            "verbose": verbose,
        },
        "predict": {
            "source": source,
            "stream": stream,
            **kwargs
        },
    }
    headers = {
        "accept": "application/json",
        "content-type": "application/json"
    }
    return httpx.post(
        f"http://localhost:{port}/api/v1/predict",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
```