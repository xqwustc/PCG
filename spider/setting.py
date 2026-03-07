# -*- coding: utf-8 -*-
# @Time    : 2025/3/6 20:01
# @Author  : WuBin
# @FileName: setting.py
# @Software: PyCharm
# @Description :
from pydantic import BaseModel, Field

class BaseExtrac(BaseModel):
    """
    For locating attributes
    """
    name:str = Field("",description="Tag name")
    class_:str = Field("",description="Class name")

class Kwarg(BaseModel):
    """
    For function parameter passing
    """
    baseExtrac:list[BaseExtrac] = Field(None,description="For function parameter passing")
    is_concat:bool = Field(True,description="")
    attr:str = Field("href")
    tops:int = Field(5)

class BaseConfig(BaseModel):
    baseurl:str = Field("",description="Base site URL")
    search_url:str = Field("",description="Search path")
    search_download_config:list[BaseExtrac] = Field()
    downpath:str = Field("./",description="Current path")
    suffix:str = Field("",description="")

class Imdb(BaseConfig):
    baseurl:str = Field("https://www.imdb.com",description="Base site URL")
    search_url:str = Field("https://www.imdb.com/find/?q={search_key}&s=tt",description="Search path")
    downpath:str = Field("./",description="Current path")
    search_download_config:list[BaseExtrac] = Field(
        [
            Kwarg(
                baseExtrac = [
                    BaseExtrac(
                        name='li',
                        class_="ipc-metadata-list-summary-item ipc-metadata-list-summary-item--click find-result-item find-title-result"
                    ),
                    BaseExtrac(
                        name="a",
                        class_="ipc-metadata-list-summary-item__t"
                    ),
                ],
                tops=1
            ),
            Kwarg(
                baseExtrac=[
                    # BaseExtrac(
                    #     name="div",
                    #     class_="sc-3b24bae4-7 kVDEyQ"
                    # ),
                    BaseExtrac(
                        name='a',
                        class_="ipc-lockup-overlay ipc-focusable"
                        )
                    ]
            ),
             Kwarg(
                 baseExtrac=[
                    BaseExtrac(
                        name="div",
                        class_="media-viewer"
                    ),
                    BaseExtrac(
                        name='img',
                        class_="sc-7c0a9e7c-0 ekJWmC"
                    )
                ],
                 attr="src",
                 is_concat=False
             )
            ],
        description="Config for downloading image URLs"
    )
    suffix:str = Field(".jpg",description="")
