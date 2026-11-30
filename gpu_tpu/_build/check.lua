function Table(el)
  io.stderr:write("colspecs=" .. tostring(el.colspecs and #el.colspecs or "nil") .. "\n")
end
