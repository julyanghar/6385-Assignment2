function Table(el)
  local a = el.aligns and #el.aligns or "nil"
  local c = el.colspecs and #el.colspecs or "nil"
  local h = el.headers and #el.headers or "nil"
  io.stderr:write("TABLE aligns="..tostring(a).." colspecs="..tostring(c).." headers="..tostring(h).."\n")
end
