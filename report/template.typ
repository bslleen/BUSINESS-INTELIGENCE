// Pandoc template: title page, table of contents, numbered sections, figures and tables that fit the page.
#let horizontalrule = line(length: 100%, stroke: 0.5pt + luma(180))
#let blue = rgb("#1f5fb0")

#set document(title: "$title$")
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.4cm))
#set text(lang: "fr", font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.68em, spacing: 1.05em)
#show link: set text(fill: blue)

// headings
#show heading: set text(fill: blue)
#show heading: set block(above: 1.5em, below: 0.9em, sticky: true)
#show heading.where(level: 1): set block(above: 2em, below: 1em)
#show heading.where(level: 1): it => { place.flush(); it }      // no figure drifts into the next chapter
#show heading.where(level: 1): set text(size: 18pt)
#show heading.where(level: 2): set text(size: 13.5pt)

// figures: the caption already holds its number
#set figure(supplement: none, numbering: none, gap: 0.8em)
// images move to the top or bottom of a page, so that text fills the space they would leave
#show figure.where(kind: image): set figure(placement: auto)
#set place(clearance: 1.6em)
#show "M/M/c": box
#set figure.caption(separator: none)
#show figure.caption: it => { set text(size: 9.5pt, fill: luma(70)); set par(justify: false); it.body }
#show figure: set block(above: 1.4em, below: 1.4em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: table): set block(breakable: false)

// tables
#set table(inset: (x: 5pt, y: 4.5pt), stroke: (x, y) => (bottom: 0.4pt + luma(200)),
  fill: (x, y) => if y == 0 { rgb("#e8f0fb") })
#show table: set text(size: 9pt)
#show table: set par(justify: false, leading: 0.5em)
#show table.cell.where(y: 0): set text(weight: "bold")

#show quote.where(block: true): it => block(width: 100%, inset: 10pt, fill: rgb("#eef4fc"), stroke: (left: 2.5pt + blue), it.body)

// ---- title page
#page(numbering: none)[
  #set align(center)
  #set par(justify: false)
  #v(1cm)
  #text(size: 14pt, weight: "bold")[$university$] \
  #v(0.2cm)
  #text(size: 12pt)[$department$]
  #v(4cm)
  #text(size: 12pt, fill: luma(90))[$subtitle$ · Module $module$]
  #v(0.6cm)
  #line(length: 70%, stroke: 1pt + blue)
  #v(0.5cm)
  #text(size: 23pt, weight: "bold", fill: blue, hyphenate: false)[$title$]
  #v(0.5cm)
  #line(length: 70%, stroke: 1pt + blue)
  #v(4cm)
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [#text(fill: luma(90))[Réalisé par] \ #v(0.1cm) #text(size: 13pt, weight: "bold")[$author$]],
    [#text(fill: luma(90))[Enseignant] \ #v(0.1cm) #text(size: 13pt, weight: "bold")[$teacher$]])
]

// ---- table of contents
#set page(numbering: "1", number-align: center)
#outline(title: "Table des matières", depth: 2, indent: 1.2em)
#pagebreak()

#set heading(numbering: "1.1")
$body$
