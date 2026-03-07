import time
from urllib.parse import urljoin
from bs4 import BeautifulSoup

from BaseSpider import BaseSpider
from setting import BaseExtrac, BaseConfig


class Spider(BaseSpider):
    def __init__(self, baseurl="", User_Agent=None, ip_pools=None):
        kw = {}

        # Set default User-Agent to avoid CloudFront blocking
        # if not User_Agent:
        #     User_Agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        # kw["User_Agent"] = User_Agent

        if ip_pools:
            kw["ip_pools"] = ip_pools

        super().__init__(**kw)

        self.baseurl = baseurl


    def search_links(self,search_url,baseExtrac:list[dict]=[],tops=5,is_concat=True,attr="href"):
        """
            Search links
        :return:
        """

        response = self.get_html(search_url)

        soup = BeautifulSoup(response.text, "html.parser")

        result = self.get_all_extrac([BaseExtrac(**item) for item in baseExtrac],[soup])

        return  [urljoin(self.baseurl if is_concat else "", item.attrs.get(attr,"")) for item in result][:tops]


    def download_image(self,url, save_path=""):

        response = self.get_html(url,stream=True)

        if response.status_code == 200:
            with open(save_path, "wb") as file:
                for chunk in response.iter_content(1024):
                    file.write(chunk)
            print(f"Image downloaded successfully: {save_path}")
        else:
            print(f"Download failed, status code: {response.status_code}")


    def download_with_config(self,config:BaseConfig,uuid="temp"):
        url = config.search_url
        # Execute search
        search_links = self.search_links(
            url,
            **config.search_download_config[0].dict()
        )

        ## Find download URL
        download_link = []
        for item in search_links:
            next_link = item
            for configs in config.search_download_config[1:]:
                next_link = self.search_links(
                    next_link,
                    **configs.dict()
                )
                if len(next_link):
                    next_link = next_link[0]
                else:
                    break

            if len(next_link):
                download_link.append(next_link)

        ## Start download
        if len(download_link) == 0:
            print(f"Not found download link: {url}")
            raise Exception(f"Not found download link: {url}")
            
        for item in download_link:
            self.download_image(
                item,
                config.downpath+uuid+config.suffix
            )


