"""Plot simulated cumulative clicks and class-status/retrain milestones."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]

def plot(video):
    timeline_path=ROOT/"data"/"sim"/f"{video}_timeline.csv"
    summary_path=ROOT/"data"/"sim"/f"{video}_summary.json"
    with timeline_path.open() as stream: rows=list(csv.DictReader(stream))
    summary=json.loads(summary_path.read_text())
    frames=[int(r["frame"]) for r in rows]; clicks=[int(r["clicks_so_far"]) for r in rows]
    counts=[int(r["n_verified"]) for r in rows]; statuses=[r["class_status"] for r in rows]
    width,height=1100,620; image=Image.new("RGB",(width,height),"white"); draw=ImageDraw.Draw(image)
    left,top,right,bottom=75,45,width-35,height-65
    colors={"UNKNOWN":"#eeeeee","LABELLED":"#dbeafe","LEARNING":"#dcfce7","CANDIDATE":"#fef3c7","AUTO":"#fed7aa"}
    x_min,x_max=min(frames),max(frames) if len(frames)>1 else min(frames)+1
    y_min,y_max=0,max(max(clicks),1)
    def xy(frame,click): return (left+(frame-x_min)/(x_max-x_min)*(right-left), bottom-(click-y_min)/(y_max-y_min)*(bottom-top))
    start=0
    for i in range(1,len(rows)+1):
        if i==len(rows) or statuses[i]!=statuses[start]:
            x1=left+(frames[start]-x_min)/(x_max-x_min)*(right-left)
            x2=left+(frames[i-1]-x_min)/(x_max-x_min)*(right-left)
            draw.rectangle((x1,top,x2,bottom),fill=colors.get(statuses[start],"#eee"))
            start=i
    points=[xy(f,c) for f,c in zip(frames,clicks)]
    if len(points)>1: draw.line(points,fill="#2458a6",width=3)
    for trigger in (10,25,50,100,200,400):
        frame=next((int(r["frame"]) for r in rows if int(r["n_verified"])>=trigger),None)
        if frame is not None:
            click=next(int(r["clicks_so_far"]) for r in rows if int(r["frame"])==frame)
            x,y=xy(frame,click); draw.ellipse((x-5,y-5,x+5,y+5),fill="#c2410c")
    draw.line((left,top,left,bottom,right,bottom),fill="#333",width=2)
    draw.text((left,15),f"BrickLoop simulated user · {video}",fill="#111")
    draw.text((right-160,bottom+30),"Frame →",fill="#111"); draw.text((5,top),"Clicks",fill="#111")
    for status,color in colors.items():
        draw.rectangle((left,top+list(colors).index(status)*19,left+14,top+8+list(colors).index(status)*19),fill=color,outline="#777")
        draw.text((left+20,top+list(colors).index(status)*19),status,fill="#222")
    path=ROOT/"data"/"sim"/f"clicks_{video}.png"; image.save(path)
    print(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--video",required=True); args=parser.parse_args(); plot(args.video)
if __name__=="__main__": main()
