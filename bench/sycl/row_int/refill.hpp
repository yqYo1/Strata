#pragma once

namespace row_trial {
// Only the serial handoff owns this scope. All other callers of the
// cache API retain synchronous copies, including decode exchanges.
inline thread_local bool handoff_pending = false;
inline thread_local unsigned handoff_copies = 0;
}
