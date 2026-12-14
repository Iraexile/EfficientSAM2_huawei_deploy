from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
paths=[R/f'public_acceptance/screenshots/slide-{i:02d}.png' for i in range(1,39)]
thumb=(400,225); sheet=Image.new('RGB',(thumb[0]*4, (thumb[1]+28)*10),(15,15,15));d=ImageDraw.Draw(sheet)
for j,p in enumerate(paths):
 im=Image.open(p).convert('RGB');im.thumbnail(thumb);x=(j%4)*400;y=(j//4)*253;sheet.paste(im,(x,y+25));d.text((x+8,y+5),f'P{j+1:02d}',fill=(225,253,9))
sheet.save(R/'STORYBOARD_CONTACT_SHEET.jpg',quality=90)
print(sheet.size)
