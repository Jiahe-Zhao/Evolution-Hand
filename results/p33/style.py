from report33 import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(s):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',s)
navy='#11293f';teal='#007c70';blue='#295ac4';grey='#536981';white='#ffffff'
def tx(x,y,t,s=25,c=navy,a='lm'):d.text((x,y),str(t),font=font(s),fill=c,anchor=a)
names=['四指','五指','六指']
