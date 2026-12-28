// The desktop drop-downs open under the pointer and on a press. A mouse press
// arrives after the hover that opened the menu, so a plain open/closed switch
// closed it again under the finger.

/** Which menu is open after a press on `id`. `pressed` is the menu an earlier
 *  press settled (null while the pointer alone has it open). */
export function menuAfterPress<Id extends string>(id: Id, open: Id | null, pressed: Id | null): Id | null {
  return open === id && pressed === id ? null : id;
}
