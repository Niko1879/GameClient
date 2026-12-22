/*
**	Command & Conquer Generals Zero Hour(tm)
**	Copyright 2025 Electronic Arts Inc.
**
**	This program is free software: you can redistribute it and/or modify
**	it under the terms of the GNU General Public License as published by
**	the Free Software Foundation, either version 3 of the License, or
**	(at your option) any later version.
**
**	This program is distributed in the hope that it will be useful,
**	but WITHOUT ANY WARRANTY; without even the implied warranty of
**	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**	GNU General Public License for more details.
**
**	You should have received a copy of the GNU General Public License
**	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

////////////////////////////////////////////////////////////////////////////////
//																																						//
//  (c) 2001-2003 Electronic Arts Inc.																				//
//																																						//
////////////////////////////////////////////////////////////////////////////////


#include "PreRTS.h"	// This must go first in EVERY cpp file in the GameEngine
#include "Common/CriticalSection.h"

// Definitions.
CriticalSection *TheAsciiStringCriticalSection = nullptr;
CriticalSection *TheUnicodeStringCriticalSection = nullptr;
CriticalSection *TheDmaCriticalSection = nullptr;
CriticalSection *TheMemoryPoolCriticalSection = nullptr;

// Out of line, so the inline assembly cannot change how callers' floating point code is compiled.
void CriticalSection::acquire()
{
	const LONG self = (LONG)GetCurrentThreadId();
	if (m_owner == self)
	{
		++m_depth;
		return;
	}
	volatile LONG *owner = &m_owner;
	for (Int tries = 0; ; ++tries)
	{
		LONG previous;
		__asm
		{
			mov ecx, owner
			mov edx, self
			xor eax, eax
			lock cmpxchg [ecx], edx
			mov previous, eax
		}
		if (previous == 0)
			break;
		// Give the holder time to finish; after a while let a lower priority holder run too.
		if (tries >= 64)
			Sleep(tries < 256 ? 0 : 1);
	}
	m_depth = 1;
}

void CriticalSection::release()
{
	if (--m_depth == 0)
		m_owner = 0;	// x86 stores are not reordered with earlier loads or stores
}

#ifdef PERF_TIMERS
PerfGather TheCritSecPerfGather("CritSec");
#endif

