// In a nonuniform region tree, the native page footnote allocator cannot
// resize already fixed cells. Probe page capacity jointly with the references.
#let paginate(runs, parallel, templates, width, gap, limit) = {
  let body = ()
  let notes = ()
  let ends = ()
  for (parts, note, finished) in runs {
    body += parts
    if finished { ends.push(body.len()) }
    if note.len() > 0 {
      let label = super(str(notes.len()+1))
      body.last() += label
      let first = label + note.first()
      notes.push((body.len(), (first,) + note.slice(1)))
    }
  }
  let flows = parallel.map(seq => {
    let text = ()
    let stops = ()
    for (pieces, _, complete) in seq {
      text += pieces
      if complete { stops.push(text.len()) }
    }
    (parts: text, ends: stops, cursor: 0)
  })
  let pending(flows) = flows.any(f => f.cursor < f.parts.len())
  let carry = ()
  let page-index = 0
  let cursor = 0
  let next-note = 0
  while cursor < body.len() or carry.len() > 0 or pending(flows) {
    assert(page-index < limit, message: "stream overflow")
    let master = templates.at(calc.min(page-index, templates.len()-1))
    let capacity = master.capacity
    let max-note = if cursor == body.len() and not pending(flows) { capacity - gap } else { capacity * 0.4 }
    let styled(parts) = text(size: 0.82em, parts.join([]))
    let depth(parts) = if parts.len() == 0 { 0pt } else {
      measure(block(width: width, styled(parts))).height + gap
    }
    let reserve(parts, budget) = {
      let lo = 0
      let hi = parts.len()
      while lo < hi {
        let mid = calc.ceil((lo+hi)/2)
        if depth(parts.slice(0, mid)) <= budget {
          lo = mid
        } else { hi = mid - 1 }
      }
      lo
    }
    let allocated = carry
    let n = reserve(allocated, max-note)
    let room = capacity - depth(allocated.slice(0,n))
    let fit(end, height) = {
      let slots = (master.slots)(height)
      assert(slots.all(s => s.last() > 0pt), message: "no room for regions")
      thread(body.slice(cursor,end), slots, partial: true, ends: ends, offset: cursor)
    }
    let (cells, count) = fit(body.len(), room)
    while next-note < notes.len() {
      let (anchor, extra) = notes.at(next-note)
      if anchor > cursor + count { break }
      let parts = allocated + if allocated.len() > 0 { paragraph-start(extra) } else { extra }
      let k = reserve(parts, max-note)
      // A continued note may consume the entire normal note budget.
      // Search for extra room only when this would strand a reference.
      if k <= allocated.len() and carry.len() > 0 {
        let low = allocated.len()
        let high = reserve(parts, capacity)
        while low < high {
          let mid = calc.ceil((low + high) / 2)
          let budget = capacity - depth(parts.slice(0,mid))
          if (master.slots)(budget).all(s => s.last() > 0pt) and fit(anchor, budget).last() == anchor - cursor {
            low = mid
          } else { high = mid - 1 }
        }
        if low > allocated.len() { k = low }
      }
      let space = capacity - depth(parts.slice(0,k))
      let (trial, size) = fit(body.len(), space)
      if k <= allocated.len() or cursor + size < anchor {
        // Including this note would move its own reference. Close the page
        // just before it, keeping the last accepted notes and their height.
        // Prefer a paragraph boundary when it keeps earlier references
        // and makes progress. Otherwise permit an intra-paragraph cut.
        let previous = if next-note > 0 { notes.at(next-note - 1).first() } else { 0 }
        let boundaries = ends.filter(n => n < anchor and n > cursor and n >= previous)
        let end = if boundaries.len() > 0 {
          boundaries.last()
        } else if previous <= cursor and carry.len() > 0 and (cursor == 0 or ends.contains(cursor)) {
          cursor
        } else { anchor - 1 }
        (cells, count) = fit(end, room)
        break
      }
      (allocated, n, room, cells, count) = (parts, k, space, trial, size)
      next-note += 1
    }
    if next-note > 0 {
      assert(notes.at(next-note - 1).first() <= cursor + count, message: "detached note")
    }
    // All streams share the same residual height and advance atomically.
    // A note-only page must not advance the other streams' cursors.
    let advanced = 0
    if count > 0 or carry.len() == 0 or cursor == body.len() {
      let chains = (master.parallel)(room)
      for i in range(flows.len()) {
        let f = flows.at(i)
        let chain = chains.at(i)
        assert(chain.all(s => s.last() > 0pt), message: "no parallel space")
        let (more, used) = thread(f.parts.slice(f.cursor), chain, partial: true, ends:f.ends, offset:f.cursor)
        cells += more
        flows.at(i).cursor += used
        advanced += used
      }
    }
    if count + advanced == 0 and carry.len() > 0 {
      n = reserve(allocated, capacity)
    }
    assert(count + advanced > 0 or n > 0, message: "pagination made no progress")
    if page-index > 0 { pagebreak() }
    let rows = ()
    if master.title != none { rows.push(master.title) }
    if count + advanced > 0 { rows.push((master.draw)(room,cells)) }
    if n > 0 { rows.push(block(width: width, styled(allocated.slice(0,n)))) }
    stack(dir: ttb, spacing: gap, ..rows)
    carry = allocated.slice(n)
    cursor += count
    page-index += 1
  }
  assert(next-note == notes.len(), message: "orphan note")
}
