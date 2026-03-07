# -*- coding: utf-8 -*-
# @Time    : 2025/3/6 20:47
# @Author  : WuBin
# @FileName: main.py
# @Software: PyCharm
# @Description :
import time

from Spider import Spider
from setting import Imdb

if __name__ == '__main__':
    search_keys = ["nihao"]

    imdb = Imdb()
    spider = Spider(baseurl=imdb.baseurl)
    for item in search_keys:
        imdb.search_url = imdb.search_url.replace("{search_key}", item)
        spider.download_with_config(imdb, uuid=item)

        time.sleep(1)