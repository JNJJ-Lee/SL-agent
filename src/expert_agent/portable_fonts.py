"""Font selection for Windows, Linux and macOS without absolute-path dependency."""
import os
from PIL import ImageFont

def portable_font(filename,size,*args,**kwargs):
    for candidate in (os.environ.get('LENSAGENT_FONT'),filename,'DejaVuSans.ttf','Arial.ttf','/System/Library/Fonts/Helvetica.ttc'):
        if not candidate:continue
        try:return ImageFont.truetype(candidate,size,*args,**kwargs)
        except OSError:pass
    try:return ImageFont.load_default(size=size)
    except TypeError:return ImageFont.load_default()
