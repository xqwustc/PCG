# -*- coding: utf-8 -*-
# @Time    : 2025/3/6 15:00
# @Author  : WuBin
# @FileName: BaseSpider.py
# @Software: PyCharm
# @Description :
import random
import requests
from pydantic import BaseModel, Field

from setting import BaseExtrac


class BaseSpider:

    def __init__(self,User_Agent=[
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        "Mozilla/5.0 (X11; Ubuntu; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36"
    ],ip_pools=None):
        self.ip_pools = ip_pools
        self.user_agents = User_Agent

    def set_header(self):
        return {
            "User-Agent": random.choice(self.user_agents),
            "Referer": "https://www.imdb.com/",
            "Accept-Language": "en-US,en;q=0.9"
        }

    def set_proxy(self):
        """Return random proxy"""
        if self.ip_pools is None:
            return {}
        return {"http": random.choice(self.ip_pools), "https": random.choice(self.ip_pools)}

    def get_html(self,url,**kw):
        try:
            response = requests.get(url, headers=self.set_header(), proxies=self.set_proxy(), timeout=5,**kw)
            response.raise_for_status()
            return response
        except requests.RequestException as e:
            print("Request failed:", e)
            return None

    def get_all_extrac(self,extrac_attrs:list[BaseExtrac]=[],soups=[]):

        result = []
        for item in soups:
            results = item.find_all(**extrac_attrs[0].dict())

            if len(extrac_attrs) > 1:
                result.extend(self.get_all_extrac(extrac_attrs[1:],results))
            else:
                result.extend(results)
        return result