-- Turns the plain Markdown of the report into real figures and captioned tables:
--   ![Figure 1](figures/x.png "80%")   +   *Figure 1. Caption*    ->  Figure with a caption and a width
--   *Tableau 1. Caption*               +   table                  ->  Table with a caption

local function caption_of(block, word)
  if block and block.t == "Para" and #block.content == 1 and block.content[1].t == "Emph" then
    local text = pandoc.utils.stringify(block)
    if text:match("^" .. word .. "%s%d+%.") then return block.content[1].content end
  end
end

function Pandoc(doc)
  local out, i, blocks = {}, 1, doc.blocks
  while i <= #blocks do
    local b, nxt = blocks[i], blocks[i + 1]
    local img = (b.t == "Figure" and b.content[1].content[1]) or (b.t == "Para" and #b.content == 1 and b.content[1])
    local fig = img and img.t == "Image" and caption_of(nxt, "Figure")
    local tab = nxt and nxt.t == "Table" and caption_of(b, "Tableau")
    if fig then
      img.attributes.width = img.title
      img.title = ""
      out[#out + 1] = pandoc.Figure({ pandoc.Plain({ img }) }, { long = { pandoc.Plain(fig) } })
      i = i + 2
    elseif tab then
      nxt.caption = { long = { pandoc.Plain(tab) } }
      out[#out + 1] = nxt
      i = i + 2
    else
      out[#out + 1] = b
      i = i + 1
    end
  end
  doc.blocks = out
  return doc
end
