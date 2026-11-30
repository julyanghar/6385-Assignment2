function Para(el)
  local f = el.content and el.content[1]
  if f and f.t == 'Strong' then
    local txt = pandoc.utils.stringify(f)
    if txt:match('^Table ') then
      return { pandoc.RawBlock('latex','\\needspace{13\\baselineskip}'), el }
    end
  end
end
