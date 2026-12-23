"""Generate synthetic, non-identifying classroom asset label illustration."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out = Path('data/vision/asset_label.png')
out.parent.mkdir(parents=True, exist_ok=True)
im = Image.new('RGB', (1100, 720), '#F0F5F9')
d = ImageDraw.Draw(im)
d.rounded_rectangle((110, 125, 990, 600), radius=35, fill='#FFFFFF', outline='#2B4C7E', width=8)
d.rectangle((110, 125, 990, 220), fill='#17304E')
font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
font_bold = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def f(path, size):
    try: return ImageFont.truetype(path, size)
    except OSError: return ImageFont.load_default()
d.text((150, 145), 'UNIVERSITY IT INVENTORY', font=f(font_bold, 42), fill='white')
for i,(k,v) in enumerate([('ASSET ID','UNI-IT-0427'),('DEVICE','Laptop'),('BRAND','EXAMPLE'),('MODEL','CLASSROOM-14'),('SERIAL','SAMPLE-000427')]):
    y=255+i*67
    d.text((155,y),k,font=f(font_bold,30),fill='#66798D')
    d.text((480,y),v,font=f(font_bold,34),fill='#17304E')
d.text((130,635),'SYNTHETIC CLASSROOM DEMO • NOT A REAL ASSET', font=f(font_bold,21),fill='#687A8B')
im.save(out)
print(out)
