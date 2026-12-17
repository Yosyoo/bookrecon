#import "regions.typ": pair, around-disc, around-profile

#let ink = rgb("173950")
#let sea = rgb("147872")
#let haze = rgb("e4f0ee")
#let coral = rgb("d65838")
#let paper = rgb("fffdf6")
#let sans = "Source Han Sans"
#let font-size = int(sys.inputs.at("pt", default: "10")) * 1pt
#let side = if sys.inputs.at("side", default: "right") == "left" { left } else { right }
#set page(width: 425pt, height: 526pt, margin: (x: 34pt, top: 32pt, bottom: 35pt), fill: paper,
 footer: context grid(columns: (1fr, auto), text(size: 8pt,fill: sea)[潮间带手记　/　海岸观察], text(fill: sea, weight: "bold")[0#counter(page).display()]))
#set text(font: "Source Han Serif", weight: "medium", size: font-size, fill: ink, lang: "zh")
#set par(leading: 0.68em, justify: true, linebreaks: "simple", spacing: 0pt)
#let tag(t) = text(font: sans, weight: "black", size: 9pt, fill: sea, t)
#let head(t) = block(above: 0pt, below: 6pt, text(font: sans, weight: "black", size: 13pt, t))
#let title(no,t,s) = {
  grid(columns: (1fr, auto), tag[海岸观察　·　#no], text(size: 8pt, fill: sea, s))
  v(5pt)
  line(length: 100%, stroke: 0.65pt + sea)
  v(9pt)
  text(font: sans, size: 24pt, weight: "black", t)
  v(18pt)
}
#let note(title,body) = block(fill: haze, width: 100%, inset: 10pt, stroke: (top: 1.6pt + sea), {
  tag(title)
  v(5pt)
  set text(size: 9pt)
  body
})
#let moon(d) = box(width: d, height: d, {
  place(top+left,circle(width: d,fill: ink))
  place(top+left,dx: d*0.23,dy: d*0.14,circle(width: d*0.45,fill:rgb("ffb66c")))
  place(top+left,dx: d*0.36,dy: d*0.103,circle(width: d*0.388,fill:ink))
  for i in range(8) {
    let y = 0.60 + 0.04*i
    let a = calc.sqrt(0.25 - (y - 0.5)*(y - 0.5)) * 0.93
    place(top+left, dx: d*(0.5 - a), dy: d*y,line(length: d*2*a,stroke: d*0.014 + rgb("6ecaba")))
    place(top+left, dx: d*(0.36 - calc.rem(i,3)*0.035), dy: d*y,line(length: d*(0.1 + calc.rem(i,4)*0.03),stroke:d*0.014 + paper))
  }
})
#title("一", "退潮以后，海水去了哪里？", "图文并排　/　异宽分栏")
#pair([
  #head[岸边的水位]
  清晨，礁石上的一道深色湿痕还留在水面之上。两个小时后，湿痕下方又露出了一小片藤壶。观察同一块岩石，便能读出潮水的升降。

  #v(7pt)
  点点白沫沿着沙滩退去，潮沟里仍有细流汇向大海。从岸边看，水似乎一直向外流。
],[
  #align(center)[#moon(87pt)]
  #v(4pt)
  #align(center)[#text(size:8pt,fill:sea)[月下的海面]]
], widths: (2.1fr, 1fr))
#v(14pt)
#line(length:100%,stroke:0.5pt + sea)
#v(12pt)
#pair(note([读图提示], [选择固定的参照物，记录水面到标记的垂直距离。每次观测应使用同一基准。]), [
  #head[把水位和流向分开记录]
  水位描述海面有多高，流向描述水体朝哪里移动。两者有关，但水位最低的时刻与水流转向的时刻未必重合。

  #v(6pt)
  海湾的形状、水深和入口宽度，都会改变这两种变化之间的时间差。
], widths:(1fr,2.3fr))
#v(16pt)
#grid(columns: (1fr,1fr),column-gutter:18pt,row-gutter:8pt,
 grid.cell(colspan:2,fill:ink,inset:(x:9pt,y:6pt),text(fill:paper,font:sans,size:10pt)[沿岸观察记录]),
 [#tag[甲　同一地点] #linebreak()在图上标出礁石边缘和水面的交点，再比较不同时间的高度。],
 [#tag[乙　不同地点] #linebreak()同一时刻，潮沟和岸边的漂浮物移动方向是否相同？])
#v(14pt)
#block(fill: haze, width:100%, inset:10pt)[
  #grid(columns:(0.8fr,1fr,1fr,1fr),column-gutter:8pt,row-gutter:8pt,
    tag[时间], [08:00], [10:00], [12:00],
    tag[水位], [1.6 m], [1.1 m], [0.8 m])
]
#v(5pt)
#text(size:8pt,fill:sea)[记录样表　·　示意数据]
#pagebreak()
#title("二", "在月光下读潮汐", "轮廓避让　/　连续正文")
#let prose = "第一轮潮水退下后，海湾渐渐安静了。站在堤岸上向远处望去，浅滩上留下了一道弯曲的水线。水线的形状随地势而变，有时绕过一片石滩，有时又隐入沙洲背后。沿着这道线行走，能看到细小的沟槽把积水送回海里。月亮升起来时，倒影在一层层波纹之间断开。观察者把每次看到的水位画在同一张纸上，横向记时间，纵向记高度。连起这些点，一条起伏的曲线便出现了。曲线的高处对应高潮，低处对应低潮。相邻的两个高潮有时并不一样高。若把不同日期的记录叠在一起，还能看到潮差在一段时间内逐渐放大，随后又慢慢缩小。记录连续的变化，比只看一张海岸照片更容易辨认这种节律。靠近河口时，河水的流量和海风也会影响观测到的水位。"
#let coast = ((0pt,40pt),(18pt,75pt),(33pt,58pt),(60pt,134pt),(87pt,83pt),(108pt,108pt),(130pt,58pt),(145pt,22pt))
#let shoreline(profile) = {
  let w = calc.max(..profile.map(p => p.last()))
  let h = profile.last().first()
  let bank(scale) = profile.map(((y,x)) => (if side == right {w - x*scale} else {x*scale},y))
  let edge = if side == right {w} else {0pt}
  box(width:w,height:h,{
    for (scale, color) in ((1,haze),(0.86,rgb("88cbbb")),(0.7,sea),(0.46,ink)) {
      let coords = ((edge,0pt),) + bank(scale) + ((edge,h),)
      place(top+left,polygon(..coords,fill:color,stroke:none))
    }
  })
}
#if sys.inputs.at("shape", default:"disc") == "disc" {
  around-disc(prose,moon(136pt),diameter:136pt,side:side)
} else {
  around-profile(prose,shoreline(coast),coast,side:side)
}
#v(15pt)
#pair([
  #head[读一条曲线]
  沿横轴选定一段时间，找出这段时间内的最高点和最低点。比较它们在纵轴上的读数，就能得到这一次的潮差。
], note([记号], [用不同形状的标记区分实测点和补测点，保留原始记录。]), widths:(1.85fr,1fr))

#v(14pt)
#block(fill:haze,width:100%,inset:11pt)[
  #grid(columns:(1fr, auto),tag[潮位变化], text(size:8pt,fill:sea)[示意曲线])
  #v(6pt)
  #layout(size => {
    let w = size.width
    let pos(k) = (k * w / 100, (23 - 16*calc.sin(7.2deg*k) - 4*calc.sin(3.6deg*k))*1pt)
    box(width:w, height:46pt, {
      for h in (5pt,23pt,41pt) {
        place(top+left,dy:h,line(length:w,stroke:0.45pt + rgb("adccc9")))
      }
      place(top+left,polygon(..range(101).map(pos), (w,46pt), (0pt,46pt), fill:sea.lighten(50%),stroke:none))
      for k in (12,38,62,88) {
        let (x,y) = pos(k)
        place(top+left,dx:x - 2.1pt,dy:y - 2.1pt, circle(radius:2.1pt,fill:coral))
      }
    })
  })
  #v(4pt)
  #set text(size:8pt,fill:sea)
  #grid(columns:(auto,1fr,auto),[清晨],align(center)[午后],[夜间])
]
