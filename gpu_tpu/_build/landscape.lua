function Table(el)
  local cols = 0
  if el.colspecs then cols = #el.colspecs
  elseif el.aligns then cols = #el.aligns end
  if cols >= 8 then
    return { pandoc.RawBlock('latex','\\begin{landscape}'), el, pandoc.RawBlock('latex','\\end{landscape}') }
  end
end
